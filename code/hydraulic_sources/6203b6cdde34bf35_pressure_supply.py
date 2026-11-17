"""Pressure/leakoff complementarity for the pinned Newtonian native EHL system.

0 <= L <= L_C, p >= p_min, (L_C-L)*(p-p_min)=0. L_C is the original
time-integrated, layer-dependent Carter potential. A pressure-constrained row
solves its actual L from continuity instead of imposing an unavailable sink.
No void storage, artificial source, front fitting, or pressure clipping is used.
An infeasible imposed-tip storage demand rejects the candidate.
"""
from __future__ import annotations

from functools import wraps
from datetime import datetime, timezone
import importlib
import inspect
import json
import hashlib
from pathlib import Path

import numpy as np
from scipy import sparse


PRESSURE_FLOOR_PA = 1.0  # Zero absolute-pressure bound plus a 1 Pa arithmetic buffer.
MAX_ACTIVE_ITERATIONS = 48


def rejected_snapshot_arrays(last, width, pressure, native_leakoff, potential,
                             pressure_bound_ids, continuity_required, zero_outflow_ids):
    """Copy a rejected solve before its leakoff argument is restored in finally.

    At this rejection point, pressure-bound rows have not committed their
    continuity-derived leakoff. Keep their candidate values separate; do not
    label the still-potential native argument as final actual leakoff.
    """
    args, operator, guess = last
    ids = np.array(args[0], dtype=int, copy=True)
    old = args[5]
    limited = np.array(pressure_bound_ids, dtype=int, copy=True)
    shut = np.array(zero_outflow_ids, dtype=int, copy=True)
    native = np.array(native_leakoff, copy=True)
    required = np.array(continuity_required, copy=True)
    if len(limited) != len(required):
        raise ValueError('Pressure-bound candidate leakoff does not match row IDs')
    if not np.all(np.isin(limited, ids)) or not np.all(np.isin(shut, ids)):
        raise ValueError('Rejected active sets are outside the actual operator rows')
    known = np.zeros(native.shape, dtype=bool)
    known[ids] = True
    known[limited] = False
    actual_known = np.full(native.shape, np.nan)
    actual_known[known] = native[known]
    candidate = np.full(native.shape, np.nan)
    candidate[limited] = required
    F = sparse.csr_matrix(operator, copy=True)
    return {
        'ids': ids, 'free_ids': np.array(args[1], dtype=int, copy=True),
        'tip_ids': np.array(args[2], dtype=int, copy=True),
        'contact_active_ids': np.array(args[15], dtype=int, copy=True),
        'imposed_tip_width_m': np.array(args[3], copy=True),
        'imposed_contact_width_m': np.array(args[4], copy=True),
        'pressure_bound_ids': limited, 'zero_outflow_ids': shut,
        'width_m': np.array(width, copy=True), 'pressure_pa': np.array(pressure, copy=True),
        'old_width_m': np.array(old.w, copy=True),
        'old_pressure_pa': np.array(old.pFluid, copy=True),
        'native_leakoff_argument_m3': native,
        'potential_leakoff_m3': np.array(potential, copy=True),
        'actual_leakoff_known_mask': known, 'known_actual_leakoff_m3': actual_known,
        'pressure_bound_continuity_candidate_m3': candidate,
        'source_m3_s': np.array(args[10], copy=True),
        'old_time_s': np.array(float(old.time)), 'dt_s': np.array(float(args[9])),
        'cell_area_m2': np.array(float(old.mesh.EltArea)),
        'last_system_guess': np.array(guess, copy=True),
        'F_data': F.data.copy(), 'F_indices': F.indices.copy(),
        'F_indptr': F.indptr.copy(), 'F_shape': np.array(F.shape, dtype=int),
    }


def pressure_rows(args, constrained, pressure_floor=None):
    """Exact linear pressure equations in native (dw_ch, dp_contact, dp_tip)."""
    ids, free, tips, imposed, bound, old, fluid, mat = args[:8]
    if pressure_floor is None:
        pressure_floor = np.asarray(mat.leakoff_pressure_floor_pa)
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
            b[i] = (pressure_floor[cell]-traction)*scale
        else:
            R[i, row] = scale
            b[i] = (pressure_floor[cell]-old.pFluid[cell])*scale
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
        # Read-only transport evidence: retain the actual converged assembly,
        # rather than rebuilding a different flux from a final aperture image.
        self.transport_payloads = {}

    def record(self, row):
        with (self.output/'iterations.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, allow_nan=False)+'\n')

    def save_rejected_snapshot(self, row, last, width, pressure, native_leakoff,
                               potential, pressure_bound_ids, continuity_required,
                               zero_outflow_ids):
        """Retain only the latest actual rejected assembly; never affect a solve.

        The existing iteration JSONL receives a small fingerprint for each
        rejection. Older full snapshots are replaced, rather than accumulated.
        """
        try:
            arrays = rejected_snapshot_arrays(last, width, pressure, native_leakoff,
                potential, pressure_bound_ids, continuity_required, zero_outflow_ids)
            folder = self.output/'latest_rejected'
            folder.mkdir(exist_ok=True)
            target = folder/'state.npz'
            temporary = folder/'state.npz.tmp'
            with temporary.open('wb') as stream:
                np.savez_compressed(stream, **arrays)
            temporary.replace(target)
            sha = hashlib.sha256(target.read_bytes()).hexdigest()
            metadata = {
                'recorded_utc': datetime.now(timezone.utc).isoformat(),
                'call': row['call'], 'iteration': row['iteration'],
                'old_time_s': row['old_time_s'], 'dt_s': row['dt_s'],
                'failure': row['failure'], 'accepted_EHL_return': False,
                'state_sha256': sha,
                'operator_origin': 'Copied directly from the current PressureSupply last EHL assembly; never rebuilt from returned width.',
                'operator_assembly_width_available': False,
                'returned_width_is_not_operator_assembly_width': True,
                'captured_before_failed_leakoff_restoration': True,
                'no_captured_native_arrays_modified': True,
                'field_meanings': {
                    'native_leakoff_argument_m3': 'Exact L argument at rejection, with shut rows zero; pressure-bound rows are not yet assigned their continuity-derived leakoff.',
                    'known_actual_leakoff_m3': 'Native continuity-row leakoff only where actual_leakoff_known_mask is true; unknown pressure-bound/outside rows are NaN.',
                    'pressure_bound_continuity_candidate_m3': 'Unclipped continuity-derived candidate on pressure_bound_ids; not committed or accepted. Other rows are NaN.',
                    'potential_leakoff_m3': 'Unmodified Carter potential copied at this EHL call entry.',
                    'width_m': 'Finite returned candidate width, not a claimed actual operator assembly width.',
                    'last_system_guess': 'Captured native system iterate; not a width field.',
                },
                'scope': 'Rejected EHL candidate only. No accepted transient state, coupled re-solve or physical validation is implied.',
                'retention': 'Latest full rejected snapshot only; iteration log retains lightweight fingerprints.',
            }
            meta_tmp = folder/'event.json.tmp'
            meta_tmp.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False), 'utf-8')
            meta_tmp.replace(folder/'event.json')
            row['rejected_snapshot'] = {'path': 'latest_rejected/state.npz', 'sha256': sha,
                                        'full_retention': 'latest_only'}
        except Exception as error:
            # Observation failures must not turn an already-rejected numerical
            # candidate into a new solver exception or alter any of its arrays.
            row['rejected_snapshot_error'] = {'type': type(error).__name__, 'message': str(error)}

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
            'pressure_floor_buffer_pa': PRESSURE_FLOOR_PA,
            'model': getattr(self,'model_name','active_pore_floor'),
            'floor_interpretation': ('No hard reservoir-pressure bound where outward leakoff is zero. A pressure-bound active row uses pi+1Pa; all cells retain an absolute 1Pa safeguard.' if getattr(self,'model_name','')=='bounded_outflow_valve' else 'Positive Carter potential: layer reservoir pressure plus 1 Pa buffer. Zero Carter potential: original 1 Pa absolute-pressure safeguard only.'),
            'constitutive_condition': ('0<=L<=L_C; L=0 permits p<=pi; 0<L<L_C requires p=pi; L=L_C permits p>=pi; 1Pa arithmetic buffer' if getattr(self,'model_name','')=='bounded_outflow_valve' else '0<=L<=L_C; p>=p_min; (L_C-L)*(p-p_min)=0'),
            'pressure_clipping': False,
            'void_storage_added': False,
            'infeasible_tip_storage_rejected': True,
            'physical_calibration_claimed': False,
            'absolute_pressure_guard_deferred_to_completed_attempt': getattr(self, 'defer_absolute_pressure_guard_to_attempt', False),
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
        if getattr(bound['mat_properties'], 'campaign_leakoff_pressure_model', '') == 'bounded_outflow_valve':
            return self.solve_valve(function, args, kwargs, bound)
        self.calls += 1
        old = bound['Fr_lstTmStp']
        L = bound['LkOff']
        potential = np.array(L, copy=True)
        material=bound['mat_properties']
        material.leakoff_pressure_floor_pa=np.where(potential>0,
            np.asarray(material.reservoir_pressure_pa)+PRESSURE_FLOOR_PA,PRESSURE_FLOOR_PA)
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
                floor = np.asarray(system_args[7].leakoff_pressure_floor_pa)
                finite_return = (np.ndim(result[0]) == 1 and np.all(np.isfinite(result[0]))
                                 and np.all(np.isfinite(result[1])))
                if finite_return:
                    w, p = result[:2]
                else:
                    w, p = self.fields_from_guess(last)
                newly_low = ids[p[ids] < floor[ids]-.01]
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
                       'new_below_pressure_floor_ids': newly_low.tolist(),
                       'negative_absolute_pressure_ids': ids[p[ids]<0.].tolist(), 'release_ids': release.tolist(),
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
                    self.transport_payloads[key] = {
                        'ids': np.array(system_args[0], dtype=int, copy=True),
                        'F': F.copy().tocsr(), 'old_width_m': np.array(old.w, copy=True),
                        'source_m3_s': np.array(Q, copy=True),
                        'actual_leakoff_m3': np.array(L, copy=True),
                        'potential_leakoff_m3': potential.copy(),
                        'old_time_s': float(old.time), 'dt_s': dt,
                    }
                    while len(self.transport_payloads) > 64:
                        self.transport_payloads.pop(next(iter(self.transport_payloads)))
                    self.certificates[key] = {
                        'time_s': float(old.time)+dt, 'old_time_s': float(old.time), 'dt_s': dt,
                        'limited_ids': self.context['limited'].tolist(),
                        'actual_leakoff_m3': float(L.sum()), 'potential_Carter_volume_m3': float(potential.sum()),
                        'actual_leakoff_sha256': sha(L), 'potential_Carter_sha256': sha(potential),
                        'maximum_leakoff_bound_excess_m3': float(max(np.max(-L),np.max(L-potential),0.)),
                        'maximum_limited_pressure_error_pa': float(np.max(np.abs(p[self.context['limited']]-floor[self.context['limited']]))) if len(self.context['limited']) else 0.,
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

    def solve_valve(self, function, args, kwargs, bound):
        """Bounded outward Carter flux with both lower and upper active bounds.

        L=0 allows p<pi; 0<L<L_C requires p=pi; L=L_C allows p>pi.
        This is a declared one-way bounded-flux approximation, not the full
        transient porous-medium diffusion law. Negative absolute pressure or
        an unsupplied imposed-tip storage requirement is still rejected.
        """
        self.calls += 1
        old, L = bound['Fr_lstTmStp'], bound['LkOff']
        potential = np.array(L, copy=True)
        material = bound['mat_properties']
        defer_absolute = bool(getattr(material, 'defer_absolute_pressure_guard_to_attempt', False))
        floor = np.where(potential > 0, np.asarray(material.reservoir_pressure_pa)+PRESSURE_FLOOR_PA, PRESSURE_FLOOR_PA)
        material.leakoff_pressure_floor_pa = floor
        ids = np.asarray(bound['EltCrack'], dtype=int)
        self.context = {'limited': np.empty(0, dtype=int), 'last': None}
        shut = np.empty(0, dtype=int)
        failed = (np.nan, np.nan, (np.nan, np.nan))
        success, seen = False, set()
        try:
            for iteration in range(MAX_ACTIVE_ITERATIONS):
                L[:] = potential
                L[shut] = 0.
                self.context['last'] = None
                result = function(*args, **kwargs)
                last = self.context['last']
                if last is None:
                    return failed
                system_args, F, guess = last
                finite = np.ndim(result[0]) == 1 and np.all(np.isfinite(result[0])) and np.all(np.isfinite(result[1]))
                w, p = result[:2] if finite else self.fields_from_guess(last)
                free = np.setdiff1d(ids, np.union1d(self.context['limited'], shut))
                activate = free[(p[free] < floor[free]-.01) & ((potential[free] > 0) | (not defer_absolute))]
                reopen = shut[p[shut] > floor[shut]+.01]
                limited = np.union1d(self.context['limited'], np.union1d(activate, reopen)).astype(int)
                next_shut = np.setdiff1d(shut, reopen)
                if not finite:
                    if np.array_equal(limited,self.context['limited']) and np.array_equal(next_shut,shut):
                        return failed
                    self.context['limited'], shut = limited, next_shut
                    continue
                n, area = len(system_args[0]), old.mesh.EltArea
                dt, Q = float(system_args[9]), system_args[10]
                pv = np.r_[p[system_args[0]], np.zeros(F.shape[1]-n)]
                demand = (dt*np.asarray(F.dot(pv)).ravel()+dt*Q[system_args[0]]/area-(w[system_args[0]]-old.w[system_args[0]]))*area
                local = np.flatnonzero(np.isin(system_args[0],self.context['limited']))
                cells, required = system_args[0][local], demand[local]
                cap = potential[cells]
                arithmetic = 256*np.finfo(float).eps*max(float(potential.sum()),float(dt*np.sum(Q)),1.)
                below = cells[required < -arithmetic]
                # Zero-Carter cells already use the absolute-pressure safeguard.
                infeasible = below[potential[below] == 0]
                shut_now = below[potential[below] > 0]
                release = cells[required > cap+arithmetic]
                limited = np.setdiff1d(limited,np.union1d(shut_now,release))
                next_shut = np.union1d(next_shut,shut_now).astype(int)
                row = dict(call=self.calls,iteration=iteration,old_time_s=float(old.time),dt_s=dt,
                    pressure_bound_ids=self.context['limited'].tolist(),zero_outflow_ids=shut.tolist(),
                    activate_ids=activate.tolist(),reopen_ids=reopen.tolist(),shut_now_ids=shut_now.tolist(),
                    release_ids=release.tolist(),infeasible_storage_ids=infeasible.tolist(),
                    minimum_fluid_pressure_pa=float(p[ids].min()),arithmetic_volume_tolerance_m3=arithmetic,
                    pressure_clipped=False,model='bounded_outflow_valve')
                if len(infeasible):
                    self.record(dict(row,accepted_EHL_return=False))
                    return failed
                stable = np.array_equal(limited,self.context['limited']) and np.array_equal(next_shut,shut)
                if stable:
                    if not defer_absolute and np.any(p[ids] < PRESSURE_FLOOR_PA-.01):
                        rejection = dict(row, accepted_EHL_return=False,
                            failure='absolute pressure below safeguard with zero available leakoff')
                        self.save_rejected_snapshot(rejection, last, w, p, L, potential,
                                                    cells, required, shut)
                        self.record(rejection)
                        return failed
                    L[cells] = np.minimum(np.maximum(required,0.),cap)
                    leaking = ids[L[ids] > 1e-13]
                    if np.any(p[leaking] < material.reservoir_pressure_pa[leaking]-.01):
                        raise RuntimeError('Valve active-set accepted outward flow below reservoir pressure')
                    def sha(array):return hashlib.sha256(np.asarray(array).tobytes()).hexdigest()
                    key=(round(float(old.time)+dt,9),sha(w),sha(p))
                    self.transport_payloads[key]=dict(ids=np.array(system_args[0],dtype=int,copy=True),F=F.copy().tocsr(),
                        old_width_m=np.array(old.w,copy=True),source_m3_s=np.array(Q,copy=True),
                        actual_leakoff_m3=np.array(L,copy=True),potential_leakoff_m3=potential.copy(),old_time_s=float(old.time),dt_s=dt)
                    while len(self.transport_payloads)>64:self.transport_payloads.pop(next(iter(self.transport_payloads)))
                    self.certificates[key]=dict(time_s=float(old.time)+dt,old_time_s=float(old.time),dt_s=dt,
                        limited_ids=self.context['limited'].tolist(),zero_outflow_ids=shut.tolist(),
                        actual_leakoff_m3=float(L.sum()),potential_Carter_volume_m3=float(potential.sum()),
                        actual_leakoff_sha256=sha(L),potential_Carter_sha256=sha(potential),
                        maximum_leakoff_bound_excess_m3=float(max(np.max(-L),np.max(L-potential),0.)),
                        maximum_limited_pressure_error_pa=float(np.max(np.abs(p[cells]-floor[cells]))) if len(cells) else 0.,
                        expected_volume_m3=float(np.sum(old.w)*area+dt*np.sum(Q)-np.sum(L)),
                        source='actual native EHL result with bounded outward-flux active sets; no fields edited')
                    self.certificates[key]['absolute_pressure_guard_deferred_to_completed_attempt'] = defer_absolute
                    self.record(dict(row,accepted_EHL_return=True,actual_leakoff_m3=float(L.sum()),potential_leakoff_m3=float(potential.sum())))
                    self.limited_calls += bool(len(cells) or len(shut))
                    success=True
                    return result
                signature=(tuple(limited),tuple(next_shut))
                if signature in seen:
                    self.record(dict(row,accepted_EHL_return=False,failure='bounded outflow active-set cycle'))
                    return failed
                seen.add(signature)
                self.record(row)
                self.context['limited'],shut=limited,next_shut
            return failed
        finally:
            if not success:
                L[:]=potential
                self.failed_calls+=1
            self.context=None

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
