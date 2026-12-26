from pathlib import Path
import argparse,faulthandler,hashlib,json,sys,time,traceback

A=Path(__file__).resolve().parent;from make_branch import R,O
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text('utf-8-sig'))


def json_scalar(value):
    import numpy as np
    if isinstance(value,np.generic):return value.item()
    raise TypeError('Unsupported JSON evidence field: '+type(value).__name__)


def write(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False,default=json_scalar),encoding='utf-8')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--case',choices=['z1977'],required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    from driver_plan import build_plan, optimize
    from make_branch import BASE
    plan=build_plan(args.output)
    if args.output.resolve().parent!=A or args.output.exists():raise ValueError('Wrong/reused output')
    if not all(sha(p)==h for p,h in plan['protected_sha256'].items()):raise ValueError('Frozen inputs changed')
    started=time.monotonic();from prepare_real_runtime import prepare
    saved,_,setup,_=prepare(args.output)
    faulthandler.dump_traceback_later(max(1.,7200-(time.monotonic()-started)),exit=True)
    import importlib,numpy as np
    from component_outer_map import prepare_outer_map
    from native_outer import ComponentOuter
    from finalize_step import inspect_final,restore_verified
    from component_restart import attach_restored_runtime
    from pyfrac.fracture_obj.fracture import Fracture
    from pyfrac.properties import InjectionProperties
    from load_saved_input import module
    sys.path.insert(0,str(O/'code'))
    from step_contract import prepare_contract,inspect_cumulative
    from accepted_checkpoint import commit_actual
    from volume_schedule import pumped
    import run as original_native_runner
    from ssd_v15.repairs import Composite
    import ssd_v15.repairs as repairs
    archived_load=repairs.load
    def local_diagnostics(relative,name):
        obj=archived_load(relative,name)
        if relative=='evidence_spool.py':obj.SSD_ROOT=args.output/'diagnostic_spool'
        return obj
    repairs.load=local_diagnostics
    from exact_geometry import validator
    independent_front_geometry=validator()
    r=setup.runtime;source=Path(plan['source']);source_manifest=plan['source_manifest_sha256']
    if source!=BASE:
        restored=restore_verified(source,saved['serializer'],source_manifest);attach_restored_runtime(r,restored,Fracture)
    from exploration_input import state_digest
    plan['physical_old_state_digest']=state_digest(r.old)
    cfg=read(Path(plan['tail_config']));r.inj=InjectionProperties(plan['rate_m3_s'],r.old.mesh,source_coordinates=[0.,0.])
    r.physical_Q=r.inj.get_injection_rate(r.old.time,r.old)
    if float(np.sum(r.physical_Q))!=plan['rate_m3_s']:raise ValueError('Actual tail injection differs')
    r.sim.maxFrontItrs=12;r.sim.finalTime=cfg['final_time_s']
    contract=prepare_contract(source,r.old,min(plan['maximum_requested_dt_s'],cfg['final_time_s']-r.old.time),r.old.timeStep_last,plan['rate_m3_s'],source_manifest,tail_config=cfg,expected_history_rows=plan['source_history_rows'],maximum_requested_dt=plan['maximum_requested_dt_s'])
    assert abs(contract['original_added_m3']-plan['source_added_m3'])<1.e-10 and contract['original_rate_m3_s']==0.8
    plan['first_step_contract']=contract
    write(args.output/'plan.json',plan)
    plan_sha=sha(args.output/'plan.json')
    globalized=module('a153_original_globalized',O/'code/accelerated_volume_v35/globalized_front.py')
    patch=Composite(args.output/'predictor_original_guards');installed=[];outer=None;cache=None;indices=None;guard=None;scheduler=None
    report=dict(case_id=args.case,status='prepared',native_attempts=0,actual_extended_maps=0,accepted_steps=0,checkpoint_commits=0,
        automatic_formal_launch=False,source_time_s=r.old.time,rate_m3_s=plan['rate_m3_s'],steps=[],latest_committed_source=str(source),latest_committed_manifest_sha256=source_manifest)
    write(args.output/'report.json',report)
    current=None
    try:
        # The complete original production prerequisite order, before Composite.
        from front_state_consistency import install_front_state_guard
        from scheduled_time_steps import install_scheduled_time_steps
        guard=install_front_state_guard()
        scheduler=install_scheduled_time_steps(cfg['snapshot_times_s'],cfg['final_time_s'])
        from ehl_operator_cache import install_ehl_operator_cache
        from active_index_cache import install_active_index_cache
        cache=install_ehl_operator_cache()
        indices=install_active_index_cache()
        patch.install()
        # Preserve the original scalar-source predictor's current-free/contact
        # mobility and supply observations before entering the private outer.
        contact=module('a177_scalar_contact',R/'contact_warm_observer.py')
        predictor_contact=contact.BoundedObservedWarmContact(patch.native.base,args.output/'predictor_contact',
            r.traction,r.old.time,contract['expected_scheduled_dt_s'],plan['maximum_predictor_contact_iterations'])
        installed.append(predictor_contact.install())
        young=module('a153_scalar_mobility',O/'code/accelerated_volume_v65/young_contact_mobility.py')
        installed.append(young.YoungContactMobility(args.output/'predictor_mobility').install())
        direct=module('a153_scalar_direct',O/'code/accelerated_volume_v35/direct_observer.py')
        installed.append(direct.DirectAssemblyObserver(patch.supply).install())
        wet=module('a153_scalar_wet',O/'code/accelerated_volume_v65/wet_flux.py')
        installed.append(wet.WetFlux(args.output/'predictor_wet',patch.native.geometry).install())
        adapter=sys.modules['a122_original_canonical_adapter']
        face_cache=optimize(plan,ComponentOuter,args.output)
        for step_number in range(1,6):
            if r.old.time==cfg['final_time_s']:break
            if report['actual_extended_maps']>=60:break
            requested_dt=min(plan['maximum_requested_dt_s'],float(cfg['final_time_s']-r.old.time))
            contract=prepare_contract(source,r.old,requested_dt,r.old.timeStep_last,plan['rate_m3_s'],source_manifest,tail_config=cfg,expected_history_rows=plan['source_history_rows']+report['checkpoint_commits'],maximum_requested_dt=plan['maximum_requested_dt_s'])
            step_output=args.output/('step_%03d'%step_number);step_output.mkdir()
            current=dict(step=step_number,status='prepared',source=str(source),source_manifest_sha256=source_manifest,
                source_time_s=r.old.time,step_contract=contract,actual_dt_s=None,actual_map_dt_s=[],actual_extended_maps=0,committed=False)
            report['steps'].append(current);write(step_output/'step_contract.json',contract)
            source_hashes=dict(saved['file_sha256']);source_hashes.update({str(p):sha(p) for p in source.iterdir() if p.is_file()})
            calls_before=report['actual_extended_maps']
            def checked_map(runtime,trial,map_dt,map_adapter,output,source_hashes):
                if current['actual_dt_s'] is None or map_dt!=current['actual_dt_s']:raise ValueError('Actual scheduled/map dt differs')
                if calls_before+outer.calls>60:raise ValueError('Global actual map budget exceeded')
                current['actual_map_dt_s'].append(float(map_dt));report['actual_extended_maps']=calls_before+outer.calls
                write(args.output/'report.json',report)
                face_cache.clear()
                print('START MAP',outer.calls,time.monotonic()-started,flush=True)
                return prepare_outer_map(runtime,trial,map_dt,map_adapter,output,source_hashes)
            outer=ComponentOuter(r,adapter,checked_map,globalized,step_output/'native_outer',source_hashes,min(12,60-calls_before))
            def scheduled_dispatch(old,C,Boundary,mat,fluid,sim,inj,actual_dt):
                if old is not r.old or C is not r.physical_C or Boundary is not None or mat is not r.mat or fluid is not r.fluid or sim is not r.sim or inj is not r.inj:raise ValueError('Scheduled original argument identity changed')
                if actual_dt!=contract['expected_scheduled_dt_s']:raise ValueError('Unexpected original scheduler dt')
                report['native_attempts']+=1
                if report['native_attempts']>5:raise ValueError('Native attempt cap exceeded')
                current['actual_dt_s']=float(actual_dt);write(args.output/'report.json',report)
                return outer.attempt(importlib.import_module('pyfrac.time_step.ts_solution'),actual_dt)
            status,candidate=scheduler.wrap_attempt(scheduled_dispatch)(r.old,r.physical_C,None,r.mat,r.fluid,r.sim,r.inj,requested_dt)
            current.update(native_status=int(status),native_outer_complete=outer.native_finished,actual_extended_maps=outer.calls,
                exploratory_input_events=outer.search_events,status='native_returned')
            report['actual_extended_maps']=calls_before+outer.calls
            if not outer.native_finished:break
            archive=saved['serializer'].save_state(step_output,'complete_unaccepted_candidate',saved['serializer'].freeze_object(candidate))
            current.update(unaccepted_candidate=archive,native_complete_candidate_archived_before_audits=True)
            write(args.output/'report.json',report)
            nine,primitives=inspect_final(outer,candidate,requested_dt,cfg['final_time_s'],independent_front_geometry,saved['serializer'])
            write(step_output/'actual_nine_checks.json',nine)
            # Original checkpoint canonical JSON accepts ordinary JSON scalars.
            nine=read(step_output/'actual_nine_checks.json')
            cumulative=inspect_cumulative(candidate,cfg,contract);write(step_output/'independent_cumulative_check.json',cumulative)
            current.update(all_original_nine_passed=nine['passed'],independent_cumulative_passed=cumulative['passed'])
            if not nine['passed'] or not cumulative['passed']:break
            checkpoint=args.output/('accepted_step_%03d'%step_number)
            current['proposed_checkpoint']=str(checkpoint);write(args.output/'report.json',report)
            restored,newrow=commit_actual(checkpoint,outer=outer,candidate=candidate,nine=nine,primitives=primitives,cumulative=cumulative,contract=contract,cfg=cfg,
                source=source,predecessor_sha256=source_manifest,serializer=saved['serializer'],archive=archive,run=step_output,plan_sha256=plan_sha,unsupported=plan['unsupported'])
            source=checkpoint;source_manifest=restored['authority'].committed_manifest_sha256
            current.update(committed=True,status='original_checks_passed_atomic_committed',manifest_sha256=source_manifest,history_row=newrow)
            report['accepted_steps']+=1;report['checkpoint_commits']+=1
            report.update(latest_committed_source=str(source),latest_committed_manifest_sha256=source_manifest)
            write(args.output/'report.json',report)
            print('ACCEPTED',step_number,newrow['pumped_since_seed_m3'],flush=True)
            attach_restored_runtime(r,restored,Fracture)
        report.update(status='bounded_original_continuation_finished',terminal_reached=bool(r.old.time==cfg['final_time_s'] and abs(pumped(cfg,r.old.time,contract['seed_time_s'])-cfg['target_added_volume_m3'])<=1.e-10))
    except BaseException as error:
        report.update(status='bounded_continuation_stopped',error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc())
        if current is not None and outer is not None:current.update(actual_extended_maps=outer.calls,exploratory_input_events=outer.search_events)
    finally:
        cleanup=[]
        for obj in reversed(installed):
            try:obj.uninstall()
            except BaseException as error:cleanup.append(repr(error))
        try:patch.uninstall()
        except BaseException as error:cleanup.append(repr(error))
        if scheduler is not None:
            try:scheduler.export(args.output/'actual_scheduler.json')
            except BaseException as error:cleanup.append(repr(error))
        for obj in (indices,cache,scheduler,guard):
            if obj is not None:
                try:obj.uninstall()
                except BaseException as error:cleanup.append(repr(error))
        report.update(cleanup_errors=cleanup,wall_s=time.monotonic()-started,protected_sources_unchanged=all(sha(p)==h for p,h in plan['protected_sha256'].items()))
        write(args.output/'report.json',report);faulthandler.cancel_dump_traceback_later()
    print(json.dumps({k:report.get(k) for k in ('status','native_attempts','actual_extended_maps','accepted_steps','terminal_reached','wall_s','protected_sources_unchanged')}))
    return 0 if report['protected_sources_unchanged'] and not report['cleanup_errors'] else 1

if __name__=='__main__':raise SystemExit(main())
