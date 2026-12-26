def solve(self, original, args, kwargs):
    requested = np.array(args[0] if args else kwargs['w_k'], copy=True)
    old = args[1] if len(args)>1 else kwargs['Fr_lstTmStp']
    sim = args[9] if len(args)>9 else kwargs['sim_properties']
    inj = args[8] if len(args)>8 else kwargs['inj_properties']
    if sim.frontAdvancing != 'implicit' or sim.get_volumeControl() or inj.modelInjLine:
        raise ValueError('Only the declared implicit, incompressible, no-injection-line case is supported')
    attempt = self.geometry.attempt
    key = (attempt['attempt'], attempt['accepted_identity'], attempt['dt_s'])
    if key != self.key:
        self.key = key
        self.last_input = self.last_output = None
        self.last_residual = float('inf')
    if self.last_output is not None and not np.array_equal(requested, self.last_output):
        raise RuntimeError('Native outer iteration changed the previous solved width')
    requested = accelerated_trial(self, old, requested)
    anchor = np.array(old.w if self.last_input is None else self.last_input, copy=True)
    prior = self.last_residual
    result = (6, None)
    for index in range(self.backtracks+1):
        alpha = self.relaxation * .5**index
        trial = requested.copy() if alpha == 1. else anchor + alpha*(requested-anchor)
        before = trial.copy()
        changed, named = list(args), dict(kwargs)
        if changed:
            changed[0] = trial
        else:
            named['w_k'] = trial
        result = original(*changed, **named)
        if not np.array_equal(trial, before):
            raise RuntimeError('Native front map mutated its trial-width argument')
        status, candidate = result
        value = residual(trial, candidate.w, np.asarray(old.EltRibbon)) if status == 1 else float('inf')
        acceptable = status == 1 and np.isfinite(value) and (
            not self.decrease or not np.isfinite(prior) or value <= 1. or value < (1.-1.e-4*alpha)*prior)
        self.record({'attempt': key[0], 'old_time_s': float(old.time), 'dt_s': key[2],
                     'backtrack': index, 'alpha': alpha, 'native_status': int(status),
                     'unrelaxed_ribbon_width_scaled_residual': value if np.isfinite(value) else None,
                     'input_candidate_used_for_next_iteration': bool(acceptable),
                     'coupled_convergence': bool(acceptable and value <= 1.),
                     'returned_arrays_modified': False})
        if acceptable:
            self.last_input, self.last_output = trial.copy(), np.array(candidate.w, copy=True)
            self.last_residual = value
            return result
    self.last_residual = float('inf')
    # The previous accepted opening is not necessarily a feasible initial
    # *iteration guess* for the next front map (its survey ribbon changed).
    # Search below that guess too, without editing any physical result.
    if self.last_input is None:
        for scale in (.99, .95, .9, .8, .5, .25, .1):
            trial = np.array(old.w, copy=True) * scale
            before = trial.copy()
            changed, named = list(args), dict(kwargs)
            if changed:
                changed[0] = trial
            else:
                named['w_k'] = trial
            result = original(*changed, **named)
            if not np.array_equal(trial, before):
                raise RuntimeError('Native front map mutated its initial trial')
            status, candidate = result
            value = residual(trial, candidate.w, np.asarray(old.EltRibbon)) if status == 1 else float('inf')
            self.record({'attempt': key[0], 'old_time_s': float(old.time), 'dt_s': key[2],
                         'initial_guess_scale': scale, 'native_status': int(status),
                         'unrelaxed_ribbon_width_scaled_residual': value if np.isfinite(value) else None,
                         'input_candidate_used_for_next_iteration': bool(status == 1 and np.isfinite(value)),
                         'coupled_convergence': bool(status == 1 and value <= 1.),
                         'returned_arrays_modified': False})
            if status == 1 and np.isfinite(value):
                self.last_input, self.last_output = trial.copy(), np.array(candidate.w, copy=True)
                self.last_residual = value
                return result
    # A physically admissible trial with a non-decreasing residual is not
    # a converged solution. Return failure, never that unaccepted candidate.
    return (int(result[0]), None) if result[0] != 1 else (6, None)
