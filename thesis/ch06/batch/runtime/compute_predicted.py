"""Run the same checkpoint driver with verified time-extrapolated starting guesses."""
from __future__ import annotations
import argparse
import hashlib
import sys
from pathlib import Path
import numpy as np
import compute as driver
from solver import HMState
from predictive_guess import install_predictor

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--predictor-seed',type=Path)
    option,remaining = p.parse_known_args()
    out = Path(remaining[remaining.index('--out')+1]).resolve()
    seed = None
    if option.predictor_seed:
        with np.load(option.predictor_seed) as z:
            values = {k:z[k].copy() for k in HMState.__dataclass_fields__}
        values['t'],values['step'] = float(values['t']),int(values['step'])
        seed = HMState(**values)
    original_build = driver.build_model
    def build(*args,**kwargs):
        sim = original_build(*args,**kwargs)
        install_predictor(sim)
        sim.predictor_previous = seed
        if seed is not None:
            np.savez_compressed(out/'predictor_seed.npz',**vars(seed))
        driver.dump(out/'predictor_settings.json',dict(
            algorithm='Linear extrapolation of initial pressure/displacement/saturation iterates only',
            coefficient='min(dt/(t_n-t_previous),1); invalid guesses fall back to the accepted state',
            physical_equations_and_acceptance_unchanged=True,
            predictor_seed_day=None if seed is None else seed.t/86400,
            source_sha256={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest()
                           for name in ('compute.py','compute_predicted.py','linear_acceleration.py','predictive_guess.py')}))
        original_advance = sim.advance
        def advance(requested_dt=None):
            previous = sim.state
            diagnostic = original_advance(requested_dt)
            sim.predictor_previous = previous
            temporary = out/'predictor_previous.npz.tmp'
            with temporary.open('wb') as stream: np.savez(stream,**vars(previous))
            temporary.replace(out/'predictor_previous.npz')
            return diagnostic
        sim.advance = advance
        return sim
    driver.build_model = build
    sys.argv = [sys.argv[0],*remaining]
    driver.main()


if __name__=='__main__':
    main()
