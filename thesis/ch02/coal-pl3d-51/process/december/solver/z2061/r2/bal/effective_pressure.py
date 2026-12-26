def solve(self, function, args, kwargs, bound):
    self.calls += 1
    old = bound['Fr_lstTmStp']
    L = bound['LkOff']
    potential = np.array(L, copy=True)
    ids = np.asarray(bound['EltCrack'], dtype=int)
    self.context = {'limited': _previous_limited(self, old, ids, bound), 'last': None}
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
            finite_return = np.ndim(result[0]) == 1 and np.all(np.isfinite(result[0])) and np.all(np.isfinite(result[1]))
            if finite_return:
                w, p = result[:2]
            else:
                w, p = self.fields_from_guess(last)
            newly_low = ids[p[ids] < 0.0]
            limited = np.union1d(self.context['limited'], newly_low).astype(int)
            if not finite_return:
                if len(limited) <= len(self.context['limited']):
                    return failed
                self.context['limited'] = limited
                continue
            n = len(system_args[0])
            pressure_vector = np.r_[p[system_args[0]], np.zeros(F.shape[1] - n)]
            dt, Q = (float(system_args[9]), system_args[10])
            area = old.mesh.EltArea
            demand = (dt * np.asarray(F.dot(pressure_vector)).ravel() + dt * Q[system_args[0]] / area - (w[system_args[0]] - old.w[system_args[0]])) * area
            local = np.flatnonzero(np.isin(system_args[0], self.context['limited']))
            required = demand[local]
            cap = potential[system_args[0][local]]
            arithmetic = 256 * np.finfo(float).eps * max(float(np.sum(potential)), float(dt * np.sum(Q)), 1.0)
            infeasible = system_args[0][local[required < -arithmetic]]
            release = system_args[0][local[required > cap + arithmetic]]
            limited = np.setdiff1d(limited, release)
            row = {'call': self.calls, 'iteration': iteration, 'old_time_s': float(old.time), 'dt_s': dt, 'limited_ids': self.context['limited'].tolist(), 'new_negative_ids': newly_low.tolist(), 'release_ids': release.tolist(), 'infeasible_storage_ids': infeasible.tolist(), 'minimum_fluid_pressure_pa': float(p[ids].min()), 'arithmetic_volume_tolerance_m3': arithmetic, 'pressure_clipped': False}
            if len(infeasible):
                row['accepted_EHL_return'] = False
                self.record(row)
                return failed
            if np.array_equal(limited, self.context['limited']) and (not len(newly_low)):
                if len(local):
                    L[system_args[0][local]] = np.minimum(np.maximum(required, 0.0), cap)
                    self.limited_calls += 1
                row.update(accepted_EHL_return=True, actual_leakoff_m3=float(L.sum()), potential_leakoff_m3=float(potential.sum()), minimum_constrained_leakoff_m3=float(required.min()) if len(required) else None, constrained_mass_residual_max_abs_m3=float(np.max(np.abs(demand[local] - L[system_args[0][local]]))) if len(local) else 0.0)
                if len(local):
                    self.record(row)

                def sha(array):
                    return hashlib.sha256(np.asarray(array).tobytes()).hexdigest()
                key = (round(float(old.time) + dt, 9), sha(w), sha(p))
                self.certificates[key] = {'time_s': float(old.time) + dt, 'old_time_s': float(old.time), 'dt_s': dt, 'limited_ids': self.context['limited'].tolist(), 'actual_leakoff_m3': float(L.sum()), 'potential_Carter_volume_m3': float(potential.sum()), 'actual_leakoff_sha256': sha(L), 'potential_Carter_sha256': sha(potential), 'maximum_leakoff_bound_excess_m3': float(max(np.max(-L), np.max(L - potential), 0.0)), 'maximum_limited_pressure_error_pa': float(np.max(np.abs(p[self.context['limited']] - PRESSURE_FLOOR_PA))) if len(self.context['limited']) else 0.0, 'expected_volume_m3': float(np.sum(old.w) * area + dt * np.sum(Q) - np.sum(L)), 'source': 'actual native EHL result; no pressure or aperture edited'}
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
