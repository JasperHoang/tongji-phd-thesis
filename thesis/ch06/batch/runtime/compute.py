"""Current V6 production with accepted-state checkpoints at exact figure dates."""
from __future__ import annotations
import os
for key in ('MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '4'
import sys
sys.dont_write_bytecode = True
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE / 'core'
sys.path.insert(0, str(ROOT))
import argparse
from dataclasses import replace
import hashlib
import json
import shutil
import time
import numpy as np
from numerics import configure_linear_solver, StepRejected
from run import parse_args, build_model
from solver import HMState
from layer_config import LayerConfig
from mesh_tools import load_mesh
from elasticity_fem import compute_stress_per_tet

D = 86400.


def dump(path, value):
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def fingerprint():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(ROOT.glob('*.py'))}


def stress(sim):
    elastic = compute_stress_per_tet(sim.mesh, sim.state.u, sim.mechanics.mp,
        lam_per_cell=sim.materials.lame_lambda, mu_per_cell=sim.materials.lame_mu)
    total = elastic.copy()
    total[:, :3] -= (sim.materials.alpha*sim.state.p)[:, None]
    comp = -total
    mean = .5*(comp[:, 0]+comp[:, 1])
    radius = np.hypot(.5*(comp[:, 0]-comp[:, 1]), comp[:, 3])
    return dict(total_stress_compression_Pa=comp, Shmin_Pa=mean-radius, SHmax_Pa=mean+radius)


def save(out, label, sim, history):
    path = out/f'state_{label}.npz'
    temp = path.with_name(path.name+'.tmp')
    # The same atomic checkpoint contains the complete committed history.
    with temp.open('wb') as stream:
        writer = np.savez if label == 'latest' else np.savez_compressed
        writer(stream, **vars(sim.state), **stress(sim), history_json=np.array(json.dumps(history)))
    temp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--end-day', type=float, default=365.)
    p.add_argument('--resume', type=Path)
    p.add_argument('--anderson-depth', type=int, default=0)
    p.add_argument('--reuse-correction', action='store_true')
    p.add_argument('--masked-anderson', action='store_true')
    opts = p.parse_args()
    out = opts.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    configure_linear_solver('pardiso')
    accelerator = None
    if opts.reuse_correction:
        from linear_acceleration import install
        accelerator = install()
    cfg = LayerConfig.from_json(opts.config)
    src = fingerprint()
    settings = dict(version='V6', model_revision='v5_fracture_restore_20260909', synthetic=False,
                    config=json.loads(opts.config.read_text(encoding='utf-8')),
                    config_source=str(opts.config.resolve()),
                    config_sha256=hashlib.sha256(opts.config.read_bytes()).hexdigest(),
                    source_sha256=src, mesh_sha256=hashlib.sha256(cfg.resolve_mesh_path().read_bytes()).hexdigest(),
                    driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    end_day=opts.end_day, requested_dt_days=2., math_threads=4,
                    reuse_correction=opts.reuse_correction, masked_anderson=opts.masked_anderson,
                    solver='Pardiso; current V6 equations and acceptance tolerances unchanged',
                    reference='each version uses its own actual saved day-0 total stress field')
    dump(out/'settings.json', settings)
    sim, history = None, []
    try:
        print('Loading restored V6 actual mesh and geostatic equilibrium...', flush=True)
        sim = build_model(cfg, load_mesh(cfg.resolve_mesh_path()), parse_args([]))
        sim.time = replace(sim.time, anderson_depth=opts.anderson_depth)
        if opts.masked_anderson:
            from linear_acceleration import install_mixed_anderson
            install_mixed_anderson(sim)
        settings['time_controls'] = vars(sim.time)
        settings['fluid_relperm'] = vars(sim.rp)
        settings['contact'] = vars(sim.mechanics.contact.params)
        settings['p0_Pa'], settings['p_wf_Pa'] = sim.p0, sim.p_wf
        settings['WI_per_fracture_m3'] = sim.grid.WI_per_fracture.tolist()
        save(out, 'day_000', sim, [])
        np.savez_compressed(out/'reference.npz', u_ref=sim.u_ref, a0=sim.a0, initial_mass=sim.initial_mass,
                            un0=sim.mechanics.contact.un0, ut0=sim.mechanics.contact.ut0,
                            sigma_n0=sim.mechanics.contact.sigma_n0)
        if opts.resume:
            previous = json.loads((opts.resume/'settings.json').read_text(encoding='utf-8'))
            assert previous['source_sha256'] == src and previous['config'] == settings['config']
            assert previous['model_revision'] == settings['model_revision']
            with np.load(opts.resume/'state_latest.npz', allow_pickle=False) as data:
                state = {key: data[key].copy() for key in HMState.__dataclass_fields__}
                state['t'], state['step'] = float(state['t']), int(state['step'])
                sim.state = HMState(**state)
                history = json.loads(str(data['history_json']))
            with np.load(opts.resume/'reference.npz') as ref:
                assert np.max(np.abs(sim.u_ref-ref['u_ref'])) < 1e-10
                for key in ('u_ref', 'a0', 'initial_mass'):
                    setattr(sim, key, ref[key].copy())
                for key in ('un0', 'ut0', 'sigma_n0'):
                    setattr(sim.mechanics.contact, key, ref[key].copy())
            assert history[-1]['time_days'] == sim.state.t/D
            for file in [*opts.resume.glob('state_day_*.npz'), opts.resume/'reference.npz']:
                shutil.copy2(file, out/file.name)
            settings['resumed_from'] = str(opts.resume.resolve())
            print(f'Resumed accepted state at {sim.state.t/D:g} days', flush=True)
        dump(out/'settings.json', settings)
        print(f'Geostatic accepted; elapsed {time.perf_counter()-started:.1f} s', flush=True)
        def observe(info):
            dump(out/'iteration.json', info)
            if info['iteration'] == 1 or info['iteration'] % 10 == 0:
                print('ITER '+json.dumps(info), flush=True)
        sim.iteration_observer = observe
        targets = sorted(set([d for d in (2., 30., 90., 180., 365.) if d <= opts.end_day]+[opts.end_day]))
        save(out, 'latest', sim, history)
        for day in targets:
            if sim.state.t > day*D+1e-7:
                assert (out/f'state_day_{int(day):03d}.npz').is_file()
                continue
            while sim.state.t < day*D-1e-7:
                if (out/'STOP').exists():
                    raise RuntimeError('Stop requested; last accepted checkpoint preserved')
                diag = sim.advance(min(sim.time.dt, day*D-sim.state.t))
                history.append(diag)
                if accelerator:
                    dump(out/'linear_statistics.json', dict(counts=accelerator.counts,
                         seconds=accelerator.seconds, max_relative_residual=accelerator.max_relative_residual))
                save(out, 'latest', sim, history)
                dump(out/'history.json', history)
                dump(out/'progress.json', dict(day=sim.state.t/D, steps=sim.state.step,
                     elapsed_seconds=time.perf_counter()-started, last_step=diag))
                print(f"ACCEPT day={sim.state.t/D:g} iterations={diag['iterations']} cutbacks={diag['cutbacks']} "
                      f"mass={diag['local_mass_residual']:.3e} elapsed={time.perf_counter()-started:.1f}s", flush=True)
            save(out, f'day_{int(day):03d}', sim, history)
        assert fingerprint() == src
        inv = sim.inventories(sim.state)[0].total()
        balance = inv+sim.state.cumulative_surface_mass+sim.state.cumulative_boundary_mass-sim.initial_mass
        summary = dict(completed=True, accepted_time_days=sim.state.t/D, accepted_steps=sim.state.step,
                       elapsed_seconds=time.perf_counter()-started,
                       maximum_local_mass_residual=max(h['local_mass_residual'] for h in history),
                       cutbacks=sum(h['cutbacks'] for h in history),
                       global_mass_error_kg_water_oil=balance.tolist(),
                       cumulative_produced_mass_kg_water_oil=sim.state.cumulative_surface_mass.tolist(),
                       cumulative_produced_local_volume_m3_water_oil=sim.state.cumulative_well_volume.tolist(),
                       source_files_unchanged=True)
        summary['geostatic_residual'] = sim.initial_geostatic_residual
        summary['initial_total_mass_kg_water_oil'] = sim.initial_mass.tolist()
        summary['final_total_mass_kg_water_oil'] = inv.tolist()
        dump(out/'summary.json', summary)
        print('DONE '+json.dumps(summary), flush=True)
    except Exception as exc:
        if sim is not None:
            save(out, 'latest', sim, history)
        dump(out/'failure.json', dict(completed=False, error=str(exc),
             accepted_time_days=None if sim is None else sim.state.t/D, elapsed_seconds=time.perf_counter()-started))
        raise


if __name__ == '__main__':
    main()
