"""Read-only checkpoint replay of an isolated front/flow numerical hypothesis."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
PROJECT = Path(r'G:\thesis_code\Fortran转Python_sr311')
sys.path.insert(0, str(ROOT/'code'))


def read(path):
    return json.loads(Path(path).read_text('utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path=Path(path)
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--checkpoint',default='capture/last_accepted_full.npz')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--dt',type=float,required=True)
    parser.add_argument('--tail-rate',type=float,required=True,help='Authorized added tail rate, m3/min')
    parser.add_argument('--alpha',type=float,default=.5)
    parser.add_argument('--backtracks',type=int,default=10)
    parser.add_argument('--front-iters',type=int,default=25)
    parser.add_argument('--decrease',action='store_true',default=True)
    parser.add_argument('--native-control',action='store_true')
    parser.add_argument('--wet',action='store_true')
    parser.add_argument('--iterative',action='store_true')
    parser.add_argument('--steps',type=int,default=3)
    args=parser.parse_args()
    if not 0<args.dt<=2. or not 25<=args.front_iters<=100 or not 1<=args.steps<=5:
        raise ValueError('Diagnostic control out of declared range')
    output=args.output.resolve();output.relative_to(ROOT)
    output.mkdir(parents=True,exist_ok=False)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
        os.environ[key]='1'
    os.environ['NUMBA_CACHE_DIR']=str(Path(os.environ['TEMP'])/'b106_front_20261008_cache')
    import numpy as np
    sys.path.insert(0,str(PROJECT/'single_fracture'))
    import run as native
    from mesh_config import make_mesh
    from geology_factory import load_geology
    from solver_compat import keep_matvec_vector
    from front_state_consistency import install_front_state_guard
    from scheduled_time_steps import install_scheduled_time_steps
    from ehl_operator_cache import install_ehl_operator_cache
    from active_index_cache import install_active_index_cache
    from ssd_v15.repairs import Composite
    import pyfrac.controller as controller
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from globalized_front import GlobalizedFront
    checkpoint=(args.source/args.checkpoint).resolve()
    schema=checkpoint.with_name(checkpoint.stem+'_schema.json')
    protected=[checkpoint,schema,args.source/'config.json',Path(__file__),Path(__file__).with_name('globalized_front.py'),Path(__file__).with_name('trial_supply.py'),Path(__file__).with_name('wet_flux.py'),Path(__file__).with_name('direct_observer.py')]
    protected.extend(Path(__file__).with_name(n) for n in ('contact_cycle.py','geometry_check.py','wet_geometry.py','authorized_schedule.py'))
    protected.append(Path(__file__).with_name('failure_geometry_trace.py'))
    protected.append(Path(__file__).with_name('field_capture_anderson.py'))
    protected.append(Path(__file__).with_name('young_contact_mobility.py'))
    protected.extend(Path(__file__).with_name(n) for n in ('release_consistent_supply.py','supply_field_capture.py'))
    linear_capture_path=ROOT/'a69/passive_linear_capture.py'
    if sha(linear_capture_path)!='30eac0cfd01f92d433ac5989632e21bfc1f82fdbad75ea87652fe13baa2bb51b':
        raise RuntimeError('Reviewed passive linear capture SHA differs')
    protected.append(linear_capture_path)
    # Freeze the complete original executed history, seed, prefix audit and
    # accepted certificates, not only the latest checkpoint/configuration.
    protected.extend(p for p in args.source.rglob('*') if p.is_file())
    original_config=read(args.source/'config.json')
    def protect_external_fields(value):
        if isinstance(value,dict):
            if 'field_file' in value:
                path=Path(value['field_file']).resolve()
                if sha(path)!=value['field_sha256']:
                    raise ValueError('Frozen stress field SHA differs')
                protected.append(path)
            for item in value.values():protect_external_fields(item)
        elif isinstance(value,list):
            for item in value:protect_external_fields(item)
    protect_external_fields(original_config)
    sources={str(p):sha(p) for p in protected}
    spec=importlib.util.spec_from_file_location('globalized_probe_serializer',PROJECT/'research/b106_scan_20261008/u013_guard_repro/observer.py')
    serializer=importlib.util.module_from_spec(spec);spec.loader.exec_module(serializer)
    with np.load(checkpoint,allow_pickle=False) as data:
        restored=serializer.thaw_object({k:data[k].copy() for k in data.files},read(schema))
    old=object.__new__(native.Fracture);old.__dict__.update(vars(restored))
    cfg=read(args.source/'config.json');mesh=make_mesh(cfg['mesh'])
    for key,value in vars(old.mesh).items():
        other=getattr(mesh,key)
        if not (np.array_equal(value,other,equal_nan=True) if isinstance(value,np.ndarray) else value==other):
            raise ValueError('Rebuilt mesh differs: '+key)
    old.mesh=mesh
    from authorized_schedule import retained_schedule
    seed=read(args.source/'results/summary.json')['seed_time_s']
    cfg, final=retained_schedule(cfg,seed,float(old.time),args.tail_rate)
    active_rate=cfg['accelerated_tail_rate_m3_s']
    args.dt=min(args.dt,final-float(old.time))
    geology=load_geology(cfg,args.source/'config.json')
    fields=geology.vector_fields(mesh.CenterCoor[:,0],mesh.CenterCoor[:,1])
    eprime=cfg['young_modulus_pa']/(1-cfg['poisson_ratio']**2)
    mat=native.MaterialProperties(mesh,eprime,toughness=fields['toughness_pa_sqrt_m'],
        confining_stress=fields['stress_pa'],Carters_coef=fields['carter_m_sqrt_s'],minimum_width=1.e-8)
    fluid=native.FluidProperties(viscosity=cfg['viscosity_pa_s'])
    schedule=cfg['injection_schedule']
    inj=native.InjectionProperties(np.asarray([[0.]+[s['start_time_s'] for s in schedule[1:]],
                                             [s['rate_m3_s'] for s in schedule]]),
        mesh,source_coordinates=[0.,0.])
    sim=native.SimulationProperties()
    sim.frontAdvancing='implicit';sim.projMethod='LS_continousfront'
    sim.useBlockToeplizCompression=True;sim.EHL_iter_lin_solve=args.iterative
    sim.enableRemeshing=False;sim.finalTime=cfg['final_time_s']
    sim.maxFrontItrs=args.front_iters
    sim.tmStpPrefactor=cfg.get('time_step_prefactor',.5)
    from pyfrac.solid.elasticity_isotropic import load_isotropic_elasticity_matrix_toepliz
    C=load_isotropic_elasticity_matrix_toepliz(mesh,eprime,C_precision=np.float64,Kernel='R0')
    keep_matvec_vector(C)
    guard=install_front_state_guard()
    scheduler=install_scheduled_time_steps(cfg['snapshot_times_s'],cfg['final_time_s'])
    cache=install_ehl_operator_cache();indices=install_active_index_cache()
    patch=Composite(output/'patch_evidence');coupling=None;trial_supply=None;direct=None;wet=None
    started=time.perf_counter()
    report={'purpose':'release_consistent_supply_with_frozen_current_mobility_bounded_steps','production_completion_claimed':False,
        'pid':os.getpid(),'started_utc':datetime.now(timezone.utc).isoformat(),
        'source':str(args.source.resolve()),'checkpoint':str(checkpoint),'old_time_s':float(old.time),
        'requested_dt_s':args.dt,'native_control':args.native_control,'front_iterations_limit':args.front_iters,
        'relaxation':args.alpha,'residual_decrease_line_search':args.decrease,'source_sha256':sources,
        'linear_solver':'iterative' if args.iterative else 'direct','wet_face_discretization':args.wet,
        'layer_Carter_coefficients_changed':False,'stress_field_changed':False,'qualified_for_publication':False}
    report.update(actual_continuation_rate_m3_s=active_rate,target_added_volume_m3=3.6,
                  planned_target_time_s=final,injection_schedule=cfg['injection_schedule'])
    write(output/'launch.json',report)
    logging.basicConfig(level=logging.WARNING)
    contact_cycle=None
    geometry_trace=None
    field_capture=None
    young_mobility=None
    release_order=None
    full_supply_capture=None
    linear_capture=None
    try:
        patch.install()
        from release_consistent_supply import ReleaseConsistentSupply
        release_order=ReleaseConsistentSupply(patch.supply).install()
        from supply_field_capture import SupplyFieldCapture
        full_supply_capture=SupplyFieldCapture(patch.supply,patch.native.geometry,output/'full_supply_capture').install()
        from contact_cycle import ContactCycle
        contact_cycle=ContactCycle(patch.native.base,output/'contact_cycle').install()
        from young_contact_mobility import YoungContactMobility
        young_mobility=YoungContactMobility(output/'young_contact_mobility').install()
        from direct_observer import DirectAssemblyObserver
        direct=DirectAssemblyObserver(patch.supply).install()
        if args.wet:
            from wet_flux import WetFlux
            wet=WetFlux(output/'wet_flux',patch.native.geometry).install()
        from trial_supply import TrialSupply
        trial_supply=TrialSupply(patch.supply,patch.native.geometry,output/'provisional_supply.jsonl').install()
        if not args.native_control:
            coupling=GlobalizedFront(patch.native.geometry,patch.output/'globalized_front',
                relaxation=args.alpha,backtracks=args.backtracks,decrease=args.decrease).install()
        if coupling is not None:
            full_supply_capture.install_map(coupling)
        from failure_geometry_trace import install as install_geometry_trace
        geometry_trace=install_geometry_trace(output/'failed_geometry_inputs')
        from field_capture_anderson import FieldCapture
        field_capture=FieldCapture(patch.native.base,patch.supply,wet,output/'field_capture').install()
        full_supply_capture.install_operator(wet)
        spec=importlib.util.spec_from_file_location('a70_passive_linear_capture',linear_capture_path)
        linear_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(linear_module)
        linear_capture=linear_module.PassiveLinearCapture(output/'one_linear_system',metadata={
            'case_id':'z2031','source':str(args.source.resolve()),'checkpoint_sha256':sha(checkpoint),
            'plan':str(args.output.parent/'candidate_2031_plan.json'),
            'plan_sha256':sha(args.output.parent/'candidate_2031_plan.json')}).install()
        report['step_reports']=[]
        requested_dt=args.dt
        for step_index in range(args.steps):
            for key in ('returned_status','returned_time_s','passed_one_step','checks',
                        'mass_relative_error','min_fluid_pressure_pa','actual_dt_s',
                        'supply_certificate','independent_geometry'):
                report.pop(key,None)
            args.dt=min(requested_dt,final-float(old.time))
            status,candidate=controller.attempt_time_step(old,C,None,mat,fluid,sim,inj,args.dt)
            report.update(returned_status=int(status),returned_time_s=float(candidate.time) if candidate is not None else None)
            if status==1:
                dt=float(candidate.time-old.time)
                expected=float(old.w.sum()*mesh.EltArea+active_rate*dt-candidate.LkOff.sum())
                volume=float(candidate.w.sum()*mesh.EltArea)
                module=sys.modules[type(patch.accepted).__module__]
                certificate=patch.supply.certificates.get(module.state_key(candidate.time,candidate.w,candidate.pFluid))
                if not certificate:
                    raise RuntimeError('No exact native supply certificate')
                minimum=float(candidate.pFluid[candidate.EltCrack].min())
                mass=abs(volume-expected)/max(abs(expected),1.e-12)
                global_total=float(candidate.w.sum()*mesh.EltArea+candidate.LkOffTotal.sum())
                old_total=float(old.w.sum()*mesh.EltArea+old.LkOffTotal.sum())
                checks={
                    'actual_step_duration':0 < dt <= args.dt+1.e-8 and candidate.time <= final+1.e-8,
                    'nonnegative_finite_pressure':minimum>=0 and bool(np.isfinite(candidate.pFluid[candidate.EltCrack]).all()),
                    'step_mass_balance':mass<=1.e-6,
                    'cumulative_balance':abs(global_total-old_total-active_rate*dt)/max(abs(global_total),1.e-12)<=1.e-6,
                    'exact_leakoff_certificate':sha_array(candidate.LkOff)==certificate['actual_leakoff_sha256'],
                    'original_Carter_cap':certificate['maximum_leakoff_bound_excess_m3']<=1.e-13,
                    'pressure_complementarity':certificate['maximum_limited_pressure_error_pa']<=.01,
                    'coupling_unrelaxed_residual':coupling is None or coupling.key is None or coupling.ready(),
                }
                from geometry_check import inspect as inspect_geometry
                geometry=inspect_geometry(old,candidate)
                checks['independent_geometry_and_nonrecession']=geometry['passed']
                report['independent_geometry']=geometry
                report.update(checks=checks,passed_one_step=all(checks.values()),mass_relative_error=mass,
                    min_fluid_pressure_pa=minimum,actual_dt_s=dt,supply_certificate=certificate)
                serializer.save_state(output,f'candidate_full_{step_index:03d}',serializer.freeze_object(candidate))
            else:
                report['passed_one_step']=False
            keys=('returned_status','returned_time_s','passed_one_step','checks','mass_relative_error','min_fluid_pressure_pa','actual_dt_s','supply_certificate','independent_geometry')
            report['step_reports'].append({key:report[key] for key in keys if key in report})
            write(output/'partial_report.json',report)
            if not report.get('passed_one_step'): break
            old=candidate
            if final-float(old.time)<=1.e-10: break
        report['accepted_steps']=sum(x.get('passed_one_step',False) for x in report['step_reports'])
        report['all_steps_passed']=bool(report['step_reports']) and all(x.get('passed_one_step') for x in report['step_reports'])
        report['target_reached_in_diagnostic']=bool(report['all_steps_passed'] and abs(float(old.time)-final)<=1.e-10)

    except Exception as error:
        report.update(passed_one_step=False,error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc())
    finally:
        if linear_capture is not None:
            linear_capture.uninstall()
        if full_supply_capture is not None:
            full_supply_capture.uninstall()
        if field_capture is not None:
            field_capture.uninstall()
        if geometry_trace is not None:
            geometry_trace()
        if trial_supply is not None:
            trial_supply.uninstall()
        if release_order is not None:
            release_order.uninstall()
        if wet is not None:
            wet.uninstall()
        if direct is not None:
            direct.uninstall()
        if young_mobility is not None:
            young_mobility.uninstall()
        if contact_cycle is not None:
            contact_cycle.uninstall()
        if coupling is not None:
            report['globalized_trial_count']=len(coupling.events)
            report['coupling_ready']=coupling.ready()
            coupling.uninstall()
        patch.uninstall()
        indices.uninstall();cache.uninstall()
        scheduler.export(output/'scheduler.json');scheduler.uninstall()
        guard.export(output/'front_state_guard.json');guard.uninstall()
        report['wall_s']=time.perf_counter()-started
        report['sources_unchanged']=all(sha(p)==h for p,h in sources.items())
        report['finished_utc']=datetime.now(timezone.utc).isoformat()
        write(output/'report.json',report)
    print(json.dumps(report,ensure_ascii=False),flush=True)
    return 0 if report.get('all_steps_passed') and report['sources_unchanged'] else 1


def sha_array(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


if __name__=='__main__':
    raise SystemExit(main())

