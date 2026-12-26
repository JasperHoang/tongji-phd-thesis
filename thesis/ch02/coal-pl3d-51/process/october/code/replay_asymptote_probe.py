"""Diagnostic one-step replay of a frozen accepted fracture, never a restart.

Rebuild the declared material and algebraic operators. Observe the exact input
to the installed reconstruction and retain a rejected field for local analysis.
No candidate is adopted by the campaign, no time history is continued, and no
configuration, solver dependency, saved fracture or in-flight run is edited.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
PROJECT=Path(r'G:\thesis_code\Fortran转Python_sr311')


def read(path):
    return json.loads(path.read_text('utf-8-sig'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--dt',type=float)
    parser.add_argument('--wet-flux',action='store_true')
    parser.add_argument('--tip-cprime-scale',type=float,default=1.)
    parser.add_argument('--tip-cell',type=int)
    parser.add_argument('--asymptotic-cprime-scale',type=float,default=1.)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
        os.environ[key]='1'
    os.environ['NUMBA_CACHE_DIR']=str(Path(os.environ['TEMP'])/'b106_front_20261008_cache')
    import numpy as np
    from scipy import sparse
    sys.path.insert(0,str(PROJECT/'single_fracture'))
    import bootstrap
    bootstrap.load_solver()
    import run as native_run
    from mesh_config import make_mesh
    from geology_factory import load_geology
    from solver_compat import keep_matvec_vector
    from pyfrac.solid.elasticity_isotropic import load_isotropic_elasticity_matrix_toepliz
    from pyfrac.solid.solid_prop import MaterialProperties
    from pyfrac.fluid.fluid_prop import FluidProperties
    from pyfrac.properties import SimulationProperties,InjectionProperties
    from pyfrac.tip.tip_inversion import TipAsymInversion
    from ehl_operator_cache import install_ehl_operator_cache
    from active_index_cache import install_active_index_cache
    from front_state_consistency import install_front_state_guard
    from scheduled_time_steps import install_scheduled_time_steps
    import pyfrac.time_step.ts_solution as dispatch
    import pyfrac.controller as controller_module
    from ssd_v15.repairs import Composite

    prefix=args.run/'capture/last_accepted_full'
    cfg_path=args.run/'config.json'
    protected=[cfg_path,prefix.with_suffix('.npz'),prefix.with_name(prefix.name+'_schema.json')]
    before={str(p.resolve()):digest(p) for p in protected}
    spec=importlib.util.spec_from_file_location('coupled_replay_reader',PROJECT/'research/b106_scan_20261008/u013_guard_repro/observer.py')
    observer=importlib.util.module_from_spec(spec);spec.loader.exec_module(observer)
    with np.load(protected[1],allow_pickle=False) as z:
        old=observer.thaw_object({k:z[k].copy() for k in z.files},read(protected[2]))
    native_old=object.__new__(native_run.Fracture)
    native_old.__dict__.update(vars(old))
    old=native_old
    cfg=read(cfg_path);mesh=make_mesh(cfg['mesh'])
    assert np.array_equal(mesh.CenterCoor,old.mesh.CenterCoor)
    old.mesh=mesh
    geology=load_geology(cfg,cfg_path)
    fields=geology.vector_fields(mesh.CenterCoor[:,0],mesh.CenterCoor[:,1])
    modulus=cfg['young_modulus_pa']/(1-cfg['poisson_ratio']**2)
    mat=MaterialProperties(mesh,modulus,toughness=fields['toughness_pa_sqrt_m'],
        confining_stress=fields['stress_pa'],Carters_coef=fields['carter_m_sqrt_s'],minimum_width=1.e-8)
    fluid=FluidProperties(viscosity=cfg['viscosity_pa_s'])
    inj=InjectionProperties(cfg['injection_rate_m3_s'],mesh,source_coordinates=[0.,0.])
    sim=SimulationProperties()
    sim.frontAdvancing='implicit';sim.projMethod='LS_continousfront'
    sim.useBlockToeplizCompression=True;sim.EHL_iter_lin_solve=True
    sim.enableRemeshing=False;sim.finalTime=cfg['final_time_s']
    sim.tmStpPrefactor=cfg.get('time_step_prefactor',.5)
    C=load_isotropic_elasticity_matrix_toepliz(mesh,modulus,C_precision=np.float64,Kernel='R0')
    keep_matvec_vector(C)
    if args.dt is None:
        path=args.run/'patch_evidence/implicit_front/iterations.jsonl'
        with path.open('rb') as stream:
            stream.seek(max(0,path.stat().st_size-8*2**20));lines=stream.read().splitlines()
        trials=[]
        for line in lines[1:]:
            try:row=json.loads(line)
            except (ValueError,UnicodeDecodeError):continue
            if row.get('phase')=='extended' and abs(row['time_s']-float(old.time))<1.e-7:
                trials.append(row)
        if not trials:raise RuntimeError('No saved trial matches the frozen accepted time')
        args.dt=trials[-1]['dt_s']

    guard=install_front_state_guard()
    scheduler=install_scheduled_time_steps(cfg['snapshot_times_s'],cfg['final_time_s'])
    cache=install_ehl_operator_cache();indices=install_active_index_cache()
    patch=None;wet=None;geometry=None;original_reconstruction=None;original_integral=None;captured=[]
    inverse_bindings=[]
    original_material_cprime=mat.Cprime.copy()
    started=time.perf_counter()
    try:
        patch=Composite(args.output/'patch_evidence')
        patch.install()
        geometry=patch.native.geometry
        if not 0.<=args.asymptotic_cprime_scale<=1.:
            raise ValueError('Diagnostic asymptotic scale must lie in [0,1]')
        if args.asymptotic_cprime_scale!=1.:
            base_inverse=TipAsymInversion
            def scaled_inverse(*inv_args,**inv_kwargs):
                changed=list(inv_args);kw=dict(inv_kwargs)
                material=changed[2] if len(changed)>2 else kw['matProp']
                view=copy.copy(material)
                view.Cprime=np.asarray(material.Cprime)*args.asymptotic_cprime_scale
                if len(changed)>2:changed[2]=view
                else:kw['matProp']=view
                return base_inverse(*changed,**kw)
            for module in list(sys.modules.values()):
                if getattr(module,'TipAsymInversion',None) is base_inverse:
                    inverse_bindings.append((module,base_inverse,scaled_inverse))
                    module.TipAsymInversion=scaled_inverse
        if args.tip_cprime_scale!=1. or args.asymptotic_cprime_scale!=1.:
            if (args.tip_cprime_scale!=1. and args.tip_cell is None) or not 0.<=args.tip_cprime_scale<=1.:
                raise ValueError('A selected tip and bounded diagnostic multiplier are required')
            original_integral=geometry.extended.Integral_over_cell
            def diagnostic_integral(*integral_args,**integral_kwargs):
                function=integral_args[4] if len(integral_args)>4 else integral_kwargs.get('function')
                if function in ('U','U1'):
                    ids=np.asarray(integral_args[0]);new_kwargs=dict(integral_kwargs)
                    c=np.array(new_kwargs['Cprime'],copy=True)
                    c*=args.asymptotic_cprime_scale
                    if args.tip_cell is not None:c[ids==args.tip_cell]*=args.tip_cprime_scale
                    new_kwargs['Cprime']=c
                    return original_integral(*integral_args,**new_kwargs)
                return original_integral(*integral_args,**integral_kwargs)
            geometry.extended.Integral_over_cell=diagnostic_integral
        if args.wet_flux:
            from wet_flux_v16.wet_flux import WetFlux
            wet=WetFlux(args.output/'wet_flux',geometry)
            wet.install()
        original_reconstruction=geometry.extended.reconstruct_front_continuous
        geometry_module=sys.modules[type(geometry).__module__]

        def record_reconstruction(*call_args,**call_kwargs):
            phi=np.asarray(call_args[0])
            accepted=geometry.previous
            region=geometry.level_utils.get_front_region(mesh,accepted.EltRibbon,phi[accepted.EltRibbon])
            baseline=geometry_module.ribbon_baseline(geometry.extended,accepted,region)
            finite=np.isfinite(phi)&np.isfinite(baseline)
            delta=np.full_like(phi,np.nan);delta[finite]=phi[finite]-baseline[finite]
            index=len(captured)
            name=f'reconstruction_{index:03d}.npz'
            np.savez_compressed(args.output/name,old_front=accepted.Ffront,old_phi=accepted.sgndDist,
                trial_phi=phi,baseline_phi=baseline,delta=delta,region=region,
                old_ribbon=accepted.EltRibbon,old_channel=accepted.EltChannel,
                old_w=accepted.w,old_p=accepted.pFluid)
            item={'file':name,'time_s':float(accepted.time),'dt_s':args.dt}
            captured.append(item)
            try:
                return original_reconstruction(*call_args,**call_kwargs)
            except Exception as error:
                item.update(error_type=type(error).__name__,error=str(error))
                raise

        geometry.extended.reconstruct_front_continuous=record_reconstruction
        canonical=geometry_module.canonical(old)
        frozen_width_probes=[]
        for dt in (1.,.1,.01,.001):
            distance=TipAsymInversion(canonical.w,canonical,mat,fluid,sim,dt)
            shift=distance+canonical.sgndDist[canonical.EltRibbon]
            frozen_width_probes.append({'dt_s':dt,'nonfinite_count':int((~np.isfinite(shift)).sum()),
                'maximum_positive_shift_m':float(np.nanmax(shift)),
                'maximum_shift_rate_m_s':float(np.nanmax(shift)/dt),
                'note':'Width held fixed only for an inversion diagnostic; not an accepted propagation step.'})
        status,candidate=controller_module.attempt_time_step(copy.deepcopy(old),C,None,mat,fluid,sim,inj,args.dt)
        report={'purpose':'diagnostic_one_step_reassembly_only','production_restart':False,
            'candidate_adopted':False,'old_time_s':float(old.time),'dt_s':args.dt,
            'returned_status':int(status),'returned_candidate_time_s':float(candidate.time) if candidate is not None else None,
            'tip_asymptote':sim.get_tipAsymptote(),'captured_reconstructions':captured,
            'frozen_width_inversion_probes':frozen_width_probes,'wall_s':time.perf_counter()-started,
            'source_run':str(args.run.resolve()),'source_sha256':before,
            'wet_flux_candidate_enabled':args.wet_flux,
            'diagnostic_tip_Cprime_multiplier':args.tip_cprime_scale,
            'diagnostic_inverse_and_forward_Cprime_scale':args.asymptotic_cprime_scale,
            'actual_Carter_material_array_unchanged':bool(np.array_equal(mat.Cprime,original_material_cprime)),
            'self_consistent_actual_leakoff_feedback_implemented':False,
            'potential_Carter_integrals_and_material_coefficients_changed':False}
        if candidate is not None and status==1:
            p=candidate.pFluid[candidate.EltCrack]
            expected=float(np.sum(old.w)*mesh.EltArea+cfg['injection_rate_m3_s']*args.dt-np.sum(candidate.LkOff))
            actual=float(np.sum(candidate.w)*mesh.EltArea)
            report.update(minimum_candidate_fluid_pressure_pa=float(np.min(p)),
                candidate_step_mass_relative_error=abs(actual-expected)/max(abs(expected),1e-12),
                candidate_Carter_volume_m3=float(np.sum(candidate.LkOff)),
                native_original_guard_and_numerical_pressure_guard_called=True)
            np.savez_compressed(args.output/'diagnostic_candidate.npz',w=candidate.w,p=candidate.pFluid,
                                front=candidate.Ffront,time_s=candidate.time)
    finally:
        if geometry is not None and original_reconstruction is not None:
            geometry.extended.reconstruct_front_continuous=original_reconstruction
        if geometry is not None and original_integral is not None:
            geometry.extended.Integral_over_cell=original_integral
        for module,original,installed in reversed(inverse_bindings):
            if module.TipAsymInversion is not installed:raise RuntimeError('Foreign inverse binding')
            module.TipAsymInversion=original
        if wet is not None:wet.uninstall()
        if patch is not None:patch.uninstall()
        indices.uninstall();cache.uninstall()
        scheduler.uninstall();guard.uninstall()
    report['sources_unchanged']=all(digest(Path(p))==sha for p,sha in before.items())
    (args.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
