"""Compare caching against the pinned stock EHL assembly and matvec."""
from __future__ import annotations

import copy
import importlib
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from ehl_operator_cache import CachedEHLOperator, OriginalEHLOperator, install_ehl_operator_cache
from solver_compat import keep_matvec_vector

from pyfrac.mesh_obj.mesh import CartesianMesh
from pyfrac.solid.elasticity_isotropic import load_isotropic_elasticity_matrix_toepliz
from pyfrac.solid.solid_prop import MaterialProperties
from pyfrac.fluid.fluid_prop import FluidProperties
from pyfrac.properties import SimulationProperties


def _real_args(*, closed=True, tip=True):
    mesh = CartesianMesh(3., 3., 7, 7)
    ids = np.array([16, 17, 18, 23, 24, 25, 30, 31, 32], dtype=int)
    active = ids[:1] if closed else np.array([], dtype=int)
    to_impose = ids[-1:] if tip else np.array([], dtype=int)
    to_solve = np.setdiff1d(ids, np.concatenate((active, to_impose)))
    crack = np.concatenate((to_solve, active, to_impose))
    c = load_isotropic_elasticity_matrix_toepliz(mesh, 15e9, C_precision=np.float64, Kernel="R0")
    keep_matvec_vector(c)
    c._set_tipcorr(np.full(len(to_impose), .7), to_impose)
    w = np.zeros(mesh.NumberOfElts)
    w[crack] = np.linspace(.0001, .001, len(crack))
    solid = MaterialProperties(mesh, 15e9, toughness=.6e6, confining_stress=32e6,
                               Carters_coef=0., minimum_width=1e-8)
    fluid = FluidProperties(viscosity=.03, compressibility=1e-9)
    sim = SimulationProperties()
    sim.solve_monolithic = False
    sim.solveDeltaP = True
    sim.solveSparse = True
    sim.gravity = False
    frac = SimpleNamespace(w=w, mesh=mesh, pFluid=np.zeros(mesh.NumberOfElts))
    frac.pFluid[crack] = c[np.ix_(crack, crack)].dot(w[crack]) + solid.SigmaO[crack]
    in_crack = np.zeros(mesh.NumberOfElts, dtype=int)
    in_crack[crack] = 1
    loc = {int(cell): i for i, cell in enumerate(crack)}
    neighbors = np.array([[loc.get(int(cell), len(crack)) for cell in mesh.NeiElements[cell_id]]
                          for cell_id in crack], dtype=int)
    q = np.zeros(mesh.NumberOfElts)
    q[24] = .02
    return (crack, to_solve, to_impose, w[to_impose].copy(), w[active].copy(), frac,
            fluid, solid, sim, .125, q, c, None, in_crack,
            np.zeros(mesh.NumberOfElts), active, neighbors, None)


def _assert_nested_equal(actual, expected):
    if sparse.issparse(expected):
        np.testing.assert_array_equal(actual.toarray(), expected.toarray())
    elif isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(actual, expected)
    elif isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected)
        for a, e in zip(actual, expected):
            _assert_nested_equal(a, e)
    else:
        assert actual == expected


@pytest.mark.parametrize("closed,tip", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("assembly", ["_getsys", "_getsys_simplif"])
def test_real_assembly_update_and_repeated_matvec_are_unchanged(closed, tip, assembly):
    args = _real_args(closed=closed, tip=tip)
    n = len(args[0])
    stock, cached = OriginalEHLOperator(n), CachedEHLOperator(n)
    x = np.zeros(n)
    x[:len(args[1])] = 1e-5
    inter = [None, np.array([], dtype=int), None]
    expected = getattr(stock, assembly)(x, copy.deepcopy(inter), *args)
    actual = getattr(cached, assembly)(x, copy.deepcopy(inter), *args)
    _assert_nested_equal(actual, expected)
    assert cached._cache_counts["cache_builds"] == 1
    assert cached.FinDiffOprtr.shape == (n, n + 1)
    trial = np.linspace(-2e-4, 3e-4, n)
    for _ in range(3):
        expected_mv = stock._matvec(trial)
        # Simulate RHS assembly leaving C on a different rectangular domain.
        args[11]._set_domain_and_codomain_IDX(args[0][:1], args[0][-2:])
        np.testing.assert_array_equal(cached._matvec(trial), expected_mv)
        np.testing.assert_array_equal(args[11].domain_INDX, args[1])
    assert cached._cache_counts["cache_builds"] == 1
    old_blocks = cached._blocks
    x[:len(args[1])] *= 2
    expected = stock._update_sys(x, copy.deepcopy(inter))
    actual = cached._update_sys(x, copy.deepcopy(inter))
    _assert_nested_equal(actual, expected)
    assert cached._blocks is not old_blocks
    assert cached._cache_counts["cache_builds"] == 2
    np.testing.assert_array_equal(cached._matvec(trial), stock._matvec(trial))


@pytest.mark.parametrize("n_ch,n_act,n_tip", [(3, 2, 2), (3, 0, 2), (3, 2, 0), (3, 0, 0), (0, 2, 2), (1, 0, 0)])
def test_empty_and_singleton_blocks_follow_original_order(n_ch, n_act, n_tip):
    args = list(_real_args())
    ids = args[0]
    args[1] = ids[:n_ch]
    args[15] = ids[n_ch:n_ch+n_act]
    args[2] = ids[n_ch+n_act:n_ch+n_act+n_tip]
    args[3] = np.full(n_tip, 1e-4)
    args[0] = np.concatenate((args[1], args[15], args[2]))
    n = n_ch+n_act+n_tip
    rng = np.random.default_rng(851)
    f = sparse.csr_matrix(rng.normal(size=(n, n + 1)))
    # Large ghost coefficients must never contribute to the real unknowns.
    f[:, n] = 1e30
    stock, cached = OriginalEHLOperator(n), CachedEHLOperator(n)
    for operator in (stock, cached):
        operator.args = tuple(args)
        operator.FinDiffOprtr = f
        operator.wcNplusHalf = args[5].w.copy()
    cached._rebuild_cache()
    x = rng.normal(size=n)
    np.testing.assert_array_equal(cached._matvec(x), stock._matvec(x))


def test_operator_replacement_and_failed_update_cannot_reuse_stale_blocks(monkeypatch):
    args = _real_args()
    n = len(args[0])
    cached = CachedEHLOperator(n)
    inter = [None, np.array([], dtype=int), None]
    cached._getsys_simplif(np.zeros(n), inter, *args)
    old_blocks = cached._blocks
    cached.FinDiffOprtr = 2 * cached.FinDiffOprtr
    trial = np.linspace(-.1, .2, n)
    expected = OriginalEHLOperator._matvec(cached, trial)
    np.testing.assert_array_equal(cached._matvec(trial), expected)
    assert cached._blocks is not old_blocks

    def fail(*unused_args):
        raise RuntimeError("assembly failed")

    monkeypatch.setattr(OriginalEHLOperator, "_update_sys", fail)
    with pytest.raises(RuntimeError, match="assembly failed"):
        cached._update_sys(np.zeros(n), inter)
    assert cached._blocks is None


def test_unsupported_input_uses_stock_matvec_and_reports_reason():
    args = list(_real_args())
    n = len(args[0])
    cached = CachedEHLOperator(n)
    cached._getsys_simplif(np.zeros(n), [None, np.array([], dtype=int), None], *args)
    args[6].rheology = "power law"
    cached._rebuild_cache()
    x = np.linspace(-.1, .2, n)
    np.testing.assert_array_equal(cached._matvec(x), OriginalEHLOperator._matvec(cached, x))
    assert cached._cache_counts["fallback:unsupported_fluid"] == 1
    assert cached._blocks is None


def test_compatibility_with_a_replaced_elastic_matvec():
    args = _real_args()
    c = args[11]
    original = c.f_matvec_fast
    calls = []

    def backend(*backend_args):
        calls.append(len(np.asarray(backend_args[0]).reshape(-1)))
        return original(*backend_args)

    c.f_matvec_fast = backend
    n = len(args[0])
    cached = CachedEHLOperator(n)
    cached._getsys_simplif(np.zeros(n), [None, np.array([], dtype=int), None], *args)
    calls.clear()
    cached._matvec(np.zeros(n))
    assert calls == [len(args[1])]
    assert c.f_matvec_fast is backend


def test_installation_is_scoped_and_reversible():
    module = importlib.import_module("pyfrac.systems.sol_sys_EHL")
    source = importlib.import_module("pyfrac.systems.make_sys_back_subst_EHL")
    old_numpy_solve = np.linalg.solve
    adapter = install_ehl_operator_cache()
    try:
        assert module.EHL_sys_obj is not OriginalEHLOperator
        assert source.EHL_sys_obj is OriginalEHLOperator
        assert np.linalg.solve is old_numpy_solve
        op = module.EHL_sys_obj(9)
        assert isinstance(op, CachedEHLOperator)
        assert adapter.report()["counts"]["operator_instances"] == 1
        with pytest.raises(RuntimeError, match="already replaced"):
            install_ehl_operator_cache()
    finally:
        adapter.uninstall()
    assert module.EHL_sys_obj is OriginalEHLOperator
    assert not adapter.report()["installed"]
    adapter.uninstall()
