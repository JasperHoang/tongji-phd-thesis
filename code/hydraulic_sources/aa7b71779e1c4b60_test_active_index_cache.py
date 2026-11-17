"""Exact integer parity and tightly scoped runtime-hook tests."""
from __future__ import annotations

import ast
import builtins
import copy
import hashlib
import importlib
import inspect
from pathlib import Path
import textwrap
from types import SimpleNamespace

import numpy as np
import pytest

import active_index_cache as index_module
from active_index_cache import (
    ActiveNeighborIndexCache, PINNED_SOURCE_SHA256,
    install_active_index_cache, original_neighbor_indices,
)
from bootstrap import load_solver

load_solver()
from pyfrac.mesh_obj.mesh import CartesianMesh


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint32])
def test_sorted_permuted_discontinuous_and_duplicate_sets(dtype):
    rng = np.random.default_rng(4819)
    neighbors = rng.integers(0, 713, size=(713, 4), dtype=dtype)
    cache = ActiveNeighborIndexCache()
    for n in [0, 1, 2, 15, 100, 600, 713]:
        selected = rng.choice(713, n, replace=False).astype(dtype)
        for active in [np.sort(selected), selected, selected[::-1], np.repeat(selected, 2)]:
            expected = original_neighbor_indices(active, neighbors)
            actual = cache(active, neighbors)
            assert actual.dtype == np.dtype(int)
            assert actual.shape == (len(active), 4)
            np.testing.assert_array_equal(actual, expected)
    assert cache.counts["lookup_allocations"] == 1
    assert cache.counts["mapping_rebuilds"] == 28


def test_boundary_self_neighbors_and_ghost_column():
    mesh = CartesianMesh(3., 4., 7, 9)
    cache = ActiveNeighborIndexCache()
    for selected in [np.array([0]), np.array([0, 1, 7, 8, 62]),
                     np.array([62, 0, 0, 62, 1, 7]), np.arange(mesh.NumberOfElts)]:
        result = cache(selected, mesh.NeiElements)
        np.testing.assert_array_equal(result, original_neighbor_indices(selected, mesh.NeiElements))
        assert result.min() >= 0
        assert result.max() <= len(selected)
    # Repeated out-of-mesh sentinel neighbours are all mapped to the same
    # stock ghost column, without negative indexing into the new lookup.
    neighbors = mesh.NeiElements.copy()
    neighbors[0] = [-1, 999, -1, 999]
    selected = np.array([0, 1, 8, 62])
    np.testing.assert_array_equal(cache(selected, neighbors)[0], [4, 4, 4, 4])


def test_active_order_mutation_contact_and_mesh_resize_rebuild_every_time():
    cache = ActiveNeighborIndexCache()
    for n in [20, 20, 7, 40]:
        neighbors = np.column_stack((np.arange(n), np.arange(n)[::-1],
                                     np.zeros(n, dtype=int), np.full(n, n - 1, dtype=int)))
        channel = np.arange(0, n, 3)
        closed = np.arange(1, n, 5)
        tip = np.arange(2, n, 4)
        active = np.concatenate((channel, closed, tip))
        for iteration in range(4):
            if iteration:
                active[:] = np.roll(active, 1)
            np.testing.assert_array_equal(cache(active, neighbors), original_neighbor_indices(active, neighbors))
        np.testing.assert_array_equal(cache(np.array([n - 1]), neighbors),
                                      original_neighbor_indices(np.array([n - 1]), neighbors))
    assert cache.counts["mapping_rebuilds"] == 20
    assert cache.counts["lookup_allocations"] == 3


def test_unusual_negative_active_indices_keep_stock_semantics():
    neighbors = np.array([[0, 1, -1, 100], [1, 0, 0, -1]])
    active = np.array([-1, 0])
    cache = ActiveNeighborIndexCache()
    np.testing.assert_array_equal(cache(active, neighbors), original_neighbor_indices(active, neighbors))
    assert cache.counts["fallback_calls"] == 1


def test_transformed_ast_is_identical_after_reversing_only_target_block(monkeypatch):
    module = importlib.import_module("pyfrac.systems.sol_sys_EHL")
    original = module.sol_sys_EHL
    before = ast.parse(textwrap.dedent(inspect.getsource(original)))
    captured = []

    def capture_compile(tree, *args, **kwargs):
        if isinstance(tree, ast.AST):
            captured.append(copy.deepcopy(tree))
        return builtins.compile(tree, *args, **kwargs)

    monkeypatch.setattr(index_module, "compile", capture_compile, raising=False)
    transformed, matches = index_module._replacement_function(original)
    assert matches == 1
    assert len(captured) == 1
    assert transformed.__globals__ is original.__globals__
    tree = captured[0]
    restored = 0
    for node in ast.walk(tree):
        for _, value in ast.iter_fields(node):
            if not isinstance(value, list):
                continue
            for position, item in enumerate(value):
                if (isinstance(item, ast.Assign) and isinstance(item.value, ast.Call)
                        and isinstance(item.value.func, ast.Name)
                        and item.value.func.id == index_module._HELPER_NAME):
                    value[position:position + 1] = ast.parse(index_module._ORIGINAL_BLOCK).body
                    restored += 1
    assert restored == 1
    assert ast.dump(tree, include_attributes=False) == ast.dump(before, include_attributes=False)
    assert hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() == PINNED_SOURCE_SHA256


@pytest.mark.parametrize("with_contact", [False, True])
def test_installed_actual_ehl_function_delivers_exact_indices_to_system_builder(monkeypatch, with_contact):
    module = importlib.import_module("pyfrac.systems.sol_sys_EHL")
    dispatcher = importlib.import_module("pyfrac.systems.sol_sys_dispatcher")
    original = module.sol_sys_EHL
    mesh = CartesianMesh(3., 4., 7, 9)
    crack = np.array([0, 1, 7, 8, 14, 15, 21, 22, 28, 29, 35])
    tip = np.array([29, 35])
    closed = np.array([8, 15]) if with_contact else np.array([], dtype=int)
    frac = SimpleNamespace(mesh=mesh, closed=closed, w=np.full(mesh.NumberOfElts, 1e-3),
                           pFluid=np.zeros(mesh.NumberOfElts))
    fluid = SimpleNamespace(turbulence=False, rheology="Newtonian")
    sim = SimpleNamespace(elastohydrSolver="RKL2", enableGPU=False, nThreads=1)
    solid = SimpleNamespace(Eprime=15e9, SigmaO=np.full(mesh.NumberOfElts, 32e6))
    in_crack = np.zeros(mesh.NumberOfElts, dtype=int)
    in_crack[crack] = 1
    q = np.zeros(mesh.NumberOfElts)
    q[14] = .02
    args = (frac, sim, fluid, solid, SimpleNamespace(), tip, None,
            np.eye(mesh.NumberOfElts), None, None, crack, in_crack,
            np.zeros(mesh.NumberOfElts), np.full(2, 1e-3), .125, q,
            None, None, None, np.array([0]))

    class CapturedSystem(Exception):
        def __init__(self, args):
            self.arguments = args

    def capture(*args):
        raise CapturedSystem(args[4:])

    monkeypatch.setattr(module, "solve_width_pressure_RKL2", capture)
    monkeypatch.setattr(module, "instrument_start", lambda *args: None)
    with pytest.raises(CapturedSystem) as stock:
        original(*args)
    adapter = install_active_index_cache()
    try:
        assert dispatcher.sol_sys_EHL is module.sol_sys_EHL
        with pytest.raises(CapturedSystem) as optimized:
            dispatcher.sol_sys_EHL(*args)
        # These are the actual crack order, solve/contact/tip partitions and
        # neighbour indices delivered by the real function to its EHL solver.
        for position in [0, 1, 2, 3, 4, 14, 15, 16]:
            np.testing.assert_array_equal(optimized.value.arguments[position],
                                          stock.value.arguments[position])
        assert adapter.report()["counts"]["calls"] == 1
    finally:
        adapter.uninstall()
    assert module.sol_sys_EHL is original
    assert dispatcher.sol_sys_EHL is original


def test_install_rejects_duplicate_and_preserves_other_hooks():
    module = importlib.import_module("pyfrac.systems.sol_sys_EHL")
    dispatcher = importlib.import_module("pyfrac.systems.sol_sys_dispatcher")
    original = module.sol_sys_EHL
    adapter = install_active_index_cache()
    installed = module.sol_sys_EHL
    try:
        with pytest.raises(RuntimeError, match="already replaced"):
            install_active_index_cache()
        dispatcher.sol_sys_EHL = object()
        with pytest.raises(RuntimeError, match="Another hook"):
            adapter.uninstall()
        assert module.sol_sys_EHL is installed
    finally:
        dispatcher.sol_sys_EHL = installed
        adapter.uninstall()
    adapter.uninstall()  # idempotent
    assert module.sol_sys_EHL is original


def test_install_rejects_unknown_vendor_digest(monkeypatch):
    monkeypatch.setattr(index_module, "PINNED_SOURCE_SHA256", "not-the-current-digest")
    with pytest.raises(RuntimeError, match="digest differs"):
        install_active_index_cache()


def test_index_and_operator_cache_hooks_share_module_globals_in_both_orders():
    from ehl_operator_cache import install_ehl_operator_cache
    for index_first in [False, True]:
        adapters = []
        try:
            installers = [install_active_index_cache, install_ehl_operator_cache]
            if not index_first:
                installers.reverse()
            adapters = [installer() for installer in installers]
            module = importlib.import_module("pyfrac.systems.sol_sys_EHL")
            assert module.sol_sys_EHL.__globals__["EHL_sys_obj"] is module.EHL_sys_obj
            assert module.sol_sys_EHL.__globals__ is module.__dict__
        finally:
            for adapter in reversed(adapters):
                adapter.uninstall()
