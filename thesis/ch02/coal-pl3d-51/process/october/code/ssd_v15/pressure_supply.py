"""Pressure/leakoff complementarity for the pinned Newtonian native EHL system.

0 <= L <= L_C, p >= p_min, (L_C-L)*(p-p_min)=0. L_C is the original
time-integrated, layer-dependent Carter potential. A pressure-constrained row
solves its actual L from continuity instead of imposing an unavailable sink.
No void storage, artificial source, front fitting, or pressure clipping is used.
An infeasible imposed-tip storage demand rejects the candidate.
"""
from __future__ import annotations

from functools import wraps
import importlib
import inspect
import json
import hashlib
from pathlib import Path

import numpy as np
from scipy import sparse


PRESSURE_FLOOR_PA = 1.0  # Zero absolute-pressure bound plus a 1 Pa arithmetic buffer.
MAX_ACTIVE_ITERATIONS = 48


def pressure_rows(args, constrained, pressure_floor=PRESSURE_FLOOR_PA):
    """Exact linear pressure equations in native (dw_ch, dp_contact, dp_tip)."""
    ids, free, tips, imposed, bound, old, fluid, mat = args[:8]
    C, boundary, active = args[11], args[12], args[15]
    if boundary is not None or fluid.compressibility != 0 or getattr(args[8], 'gravity', False):
        raise ValueError("Only the declared unbounded incompressible Newtonian case is supported")
    ids, free, tips, active = [np.asarray(a, dtype=int) for a in (ids, free, tips, active)]
    rows = np.flatnonzero(np.isin(ids, constrained))
    R = sparse.lil_matrix((len(rows), len(ids)), dtype=float)
    b = np.empty(len(rows))
    base = np.array(old.w, copy=True)
    base[tips] = imposed
    base[active] = bound
    scale = 1. / max(abs(float(C.diag_val)), 1.)
    for i, row in enumerate(rows):
        cell = ids[row]
        if row < len(free):
            R[i, :len(free)] = C[np.ix_([cell], free)] * scale
            traction = float((C[np.ix_([cell], ids)] @ base[ids]).item()) + mat.SigmaO[cell]
            b[i] = (pressure_floor-traction)*scale
        else:
            R[i, row] = scale
            b[i] = (pressure_floor-old.pFluid[cell])*scale
    return rows, R.tocsr(), b


class PressureSupply:
    def __init__(self, output):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        self.context = None
        self.bindings = []
        self.calls = 0
        self.limited_calls = 0
        self.failed_calls = 0
        self.certificates = {}

    def record(self, row):
        with (self.output/'iterations.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, allow_nan=False)+'\n')

    def install(self):
        owner = self
        module = importlib.import_module('pyfrac.systems.make_sys_back_subst_EHL')
        ehl = importlib.import_module('pyfrac.systems.sol_sys_EHL')
        parent = ehl.EHL_sys_obj
        if not issubclass(parent, module.EHL_sys_obj):
            raise RuntimeError('Unexpected native EHL class hierarchy')

        class SupplySystem(parent):
            def __init__(self, *args, **kwargs):
                self._supply_rows = None
                super().__init__(*args, **kwargs)

            def _supply_setup(self, args):
                self._supply_rows = None
                if owner.context is not None and len(owner.context['limited']):
                    self._supply_rows = pressure_rows(args, owner.context['limited'])

            def _supply_matrix(self, result):
                A, b, *tail = result
                if self._supply_rows is not None:
                    rows, R, rhs = self._supply_rows
                    A = A.tolil(copy=True)
                    A[rows, :] = R
                    b = np.array(b, copy=True)
                    b[rows] = rhs
                    A = A.tocsc()
                return A, b, *tail

            def _getsys(self, solk, interItr, *args):
                self._supply_setup(args)
                return self._supply_matrix(super()._getsys(solk, interItr, *args))

            def _getsys_simplif(self, solk, interItr, *args, **kwargs):
                self._supply_setup(args)
                return self._supply_matrix(super()._getsys_simplif(solk, interItr, *args, **kwargs))

            def _update_sys(self, solk, interItr):
                result = super()._update_sys(solk, interItr)
                if owner.context is not None:
                    owner.context['last'] = (self.args, self.FinDiffOprtr.copy(), np.array(solk, copy=True))
                if self._supply_rows is not None:
                    rows, R, rhs = self._supply_rows
                    b = np.array(result[0], copy=True)
                    b[rows] = rhs
                    result = (b, *result[1:])
                return result

            def _matvec(self, x):
                result = super()._matvec(x)
                if self._supply_rows is not None:
                    rows, R, rhs = self._supply_rows
                    result[rows] = np.asarray(R.dot(x)).reshape(-1)
                return result

        for mod in (ehl,):
            self.bindings.append((mod, 'EHL_sys_obj', parent, SupplySystem))
            mod.EHL_sys_obj = SupplySystem
        (self.output/'model.json').write_text(json.dumps({
            'user_authorized': True,
            'layer_Carter_coefficients_changed': False,
            'potential_Carter_volume_recomputed': False,
            'pressure_floor_pa': PRESSURE_FLOOR_PA,
            'floor_interpretation': 'Zero absolute-pressure lower bound with a 1 Pa arithmetic buffer; not a measured reservoir pore pressure.',
            'constitutive_condition': '0<=L<=L_C; p>=p_min; (L_C-L)*(p-p_min)=0',
            'pressure_clipping': False,
            'void_storage_added': False,
            'infeasible_tip_storage_rejected': True,
            'physical_calibration_claimed': False,
        }, indent=2), encoding='utf-8')
        return self

    def install_solve(self):
        owner = self
        ehl = importlib.import_module('pyfrac.systems.sol_sys_EHL')
        dispatcher = importlib.import_module('pyfrac.systems.sol_sys_dispatcher')
        bindings = []
        for mod in (ehl, dispatcher):
            original = mod.sol_sys_EHL

            def wrap(function):
                @wraps(function)
                def constrained(*args, **kwargs):
                    if owner.context is not None:
                        return function(*args, **kwargs)
                    bound = inspect.signature(function).bind(*args, **kwargs).arguments
                    return owner.solve(function, args, kwargs, bound)
                return constrained

            installed = wrap(original)
            bindings.append((mod, 'sol_sys_EHL', original, installed))
            mod.sol_sys_EHL = installed

        class SolveBindings:
            def uninstall(self):
                for mod, name, original, installed in reversed(bindings):
                    if getattr(mod, name) is not installed:
                        raise RuntimeError('Foreign supply solver alias')
                    setattr(mod, name, original)
        return SolveBindings()

    @staticmethod
    def fields_from_guess(last):
        args, F, x = last
        ids, free, tips, imposed, widths, old, fluid, mat = args[:8]
        active, C = args[15], args[11]
        w = np.array(old.w, copy=True)
        w[free] += x[:len(free)]
        w[tips] = imposed
        w[active] = widths
        p = np.array(old.pFluid, copy=True)
        C._set_domain_and_codomain_IDX(ids, free)
        p[free] = C._matvec(w[ids])+mat.SigmaO[free]
        order = np.r_[active, tips]
        p[order] += x[len(free):]
        return w, p

    def solve(self, function, args, kwargs, bound):
        self.calls += 1
        old = bound['Fr_lstTmStp']
        L = bound['LkOff']
        potential = np.array(L, copy=True)
        ids = np.asarray(bound['EltCrack'], dtype=int)
        self.context = {'limited': np.empty(0, dtype=int), 'last': None}
        failed = (np.nan, np.nan, (np.nan, np.nan))
        success = False
        seen = set()
        try:
            for iteration in range(MAX_ACTIVE_ITERATIONS):
                L[:] = potential
                self.context['last'] = None
                result = function(*args, **kwargs)
                last = self.context['last']
                if last is None:
                    return failed
                system_args, F, guess = last
                finite_return = (np.ndim(result[0]) == 1 and np.all(np.isfinite(result[0]))
                                 and np.all(np.isfinite(result[1])))
                if finite_return:
                    w, p = result[:2]
                else:
                    w, p = self.fields_from_guess(last)
                newly_low = ids[p[ids] < 0.]
                limited = np.union1d(self.context['limited'], newly_low).astype(int)
                # An inner contact solve can fail before returning its arrays.
                # Its actual last iterate is used only to choose the next active
                # pressure set, never as an accepted transient state.
                if not finite_return:
                    if len(limited) <= len(self.context['limited']):
                        return failed
                    self.context['limited'] = limited
                    continue
                n = len(system_args[0])
                pressure_vector = np.r_[p[system_args[0]], np.zeros(F.shape[1]-n)]
                dt, Q = float(system_args[9]), system_args[10]
                area = old.mesh.EltArea
                demand = (dt*np.asarray(F.dot(pressure_vector)).ravel()
                          + dt*Q[system_args[0]]/area - (w[system_args[0]]-old.w[system_args[0]])) * area
                local = np.flatnonzero(np.isin(system_args[0], self.context['limited']))
                required = demand[local]
                cap = potential[system_args[0][local]]
                arithmetic = 256*np.finfo(float).eps * max(float(np.sum(potential)), float(dt*np.sum(Q)), 1.)
                infeasible = system_args[0][local[required < -arithmetic]]
                release = system_args[0][local[required > cap+arithmetic]]
                limited = np.setdiff1d(limited, release)
                row = {'call': self.calls, 'iteration': iteration,
                       'old_time_s': float(old.time), 'dt_s': dt,
                       'limited_ids': self.context['limited'].tolist(),
                       'new_negative_ids': newly_low.tolist(), 'release_ids': release.tolist(),
                       'infeasible_storage_ids': infeasible.tolist(),
                       'minimum_fluid_pressure_pa': float(p[ids].min()),
                       'arithmetic_volume_tolerance_m3': arithmetic,
                       'pressure_clipped': False}
                if len(infeasible):
                    row['accepted_EHL_return'] = False
                    self.record(row)
                    return failed
                if np.array_equal(limited, self.context['limited']) and not len(newly_low):
                    if len(local):
                        L[system_args[0][local]] = np.minimum(np.maximum(required, 0.), cap)
                        self.limited_calls += 1
                    row.update(accepted_EHL_return=True, actual_leakoff_m3=float(L.sum()),
                               potential_leakoff_m3=float(potential.sum()),
                               minimum_constrained_leakoff_m3=float(required.min()) if len(required) else None,
                               constrained_mass_residual_max_abs_m3=float(np.max(np.abs(demand[local]-L[system_args[0][local]]))) if len(local) else 0.)
                    if len(local):
                        self.record(row)
                    def sha(array):
                        return hashlib.sha256(np.asarray(array).tobytes()).hexdigest()
                    key = (round(float(old.time)+dt, 9), sha(w), sha(p))
                    self.certificates[key] = {
                        'time_s': float(old.time)+dt, 'old_time_s': float(old.time), 'dt_s': dt,
                        'limited_ids': self.context['limited'].tolist(),
                        'actual_leakoff_m3': float(L.sum()), 'potential_Carter_volume_m3': float(potential.sum()),
                        'actual_leakoff_sha256': sha(L), 'potential_Carter_sha256': sha(potential),
                        'maximum_leakoff_bound_excess_m3': float(max(np.max(-L),np.max(L-potential),0.)),
                        'maximum_limited_pressure_error_pa': float(np.max(np.abs(p[self.context['limited']]-PRESSURE_FLOOR_PA))) if len(self.context['limited']) else 0.,
                        'expected_volume_m3': float(np.sum(old.w)*area+dt*np.sum(Q)-np.sum(L)),
                        'source': 'actual native EHL result; no pressure or aperture edited',
                    }
                    success = True
                    return result
                signature = tuple(limited)
                if signature in seen:
                    row.update(accepted_EHL_return=False, failure='pressure/leakoff active-set cycle')
                    self.record(row)
                    return failed
                seen.add(signature)
                self.record(row)
                self.context['limited'] = limited
            return failed
        finally:
            if not success:
                L[:] = potential
                self.failed_calls += 1
            self.context = None

    def uninstall(self):
        for mod, name, original, installed in reversed(self.bindings):
            if getattr(mod, name) is not installed:
                raise RuntimeError('Foreign supply-system class')
            setattr(mod, name, original)
        self.bindings.clear()
        (self.output/'report.json').write_text(json.dumps({
            'calls': self.calls, 'limited_calls': self.limited_calls,
            'failed_calls': self.failed_calls, 'pressure_clipped': False,
            'all_native_bindings_restored': True,
        }, indent=2), encoding='utf-8')
