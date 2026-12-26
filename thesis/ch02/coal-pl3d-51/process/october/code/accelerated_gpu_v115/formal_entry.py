"""Frozen v67 formal continuation with only a scoped GPU R0 matvec callback."""
from pathlib import Path
import importlib.util,os,sys,time,traceback
from datetime import datetime,timezone
from gpu_session import ASCII_ROOT,GPUSession,LocalRuntime,write_report
from formal_contract import A,OUT,read,sha,validate

SINGLE=Path(r'G:\thesis_code\Fortran转Python_sr311\single_fracture')

def manifest_writer(original,target,extra):
    def write(path,value):
        if Path(path)==target:
            assert value['mode']=='accelerated_volume_v67_current_mobility'
            assert value['linear_solver']=='native_direct'
            frozen=value['sources_sha256']
            for p,h in extra.items():
                assert p not in frozen or frozen[p]==h
            # Same dict as frozen v67's final unchanged-source check. Metadata only.
            frozen.update(extra)
            value['elastic_matvec_backend']='GPU FP64 Isotropic_R0 callback with explicit small-block CPU routing'
            value['fluid_linear_solver_backend']='unchanged CPU direct Ax=b'
            value['full_GPU_solver']=False
            value['GPU_runtime_sources_frozen']=True
        return original(path,value)
    return write

def main():
    plan=validate(read(A/'handoff_plan.json')['z2025'])
    assert sys.argv[1:]==plan['command'][4:],'Entry arguments differ from approved exact plan'
    output=Path(plan['output'])
    final_report=A/'gpu_session.json';live_report=A/'gpu_backend_live.json'
    assert not final_report.exists() and not live_report.exists(),'Preserve previous runtime evidence'
    frozen=dict(plan['required_sha256'])
    for p in (A/'handoff_plan.json',A/'handoff_approval.json',A/'human_authorization.json'):
        frozen[str(p)]=sha(p)
    report={'status':'initializing','pid':os.getpid(),'started_utc':datetime.now(timezone.utc).isoformat(),
        'numerical_entry':str(OUT/'code/accelerated_volume_v67/high_rate_continue_full_state.py'),
        'source':plan['source'],'output':str(output),'plan_sha256':sha(A/'handoff_plan.json'),
        'backend_scope':'CPU direct Ax=b + GPU FP64 R0 elastic matvec only','full_GPU_solver':False,
        'whole_case_acceleration_proven':False,'terminal_audit_required':True,
        'temp_directory':str(ASCII_ROOT/'gpu115')}
    write_report(live_report,{**report,'GPU_activity_observed':False,'actual_completed_GPU_callbacks':0,
        'terminal_completion_claimed':False})
    started=time.perf_counter();session=None;module=None;original_write=None;writer=None;code=1
    try:
        with LocalRuntime(ASCII_ROOT/'gpu115'):
            sys.path.insert(0,str(SINGLE))
            from bootstrap import load_solver
            load_solver()
            import solver_compat
            import pyfrac.controller as controller
            from gpu_elasticity import install_gpu_elasticity
            session=GPUSession(solver_compat,controller,install_gpu_elasticity,stats_path=live_report).install()
            try:
                entry=OUT/'code/accelerated_volume_v67/high_rate_continue_full_state.py'
                spec=importlib.util.spec_from_file_location('gpu115_frozen_v67',entry)
                module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
                original_write=module.write
                writer=manifest_writer(original_write,output/'continuation_manifest.json',frozen)
                module.write=writer
                code=module.main()
                report.update(status='formal_returned',native_return_code=code)
            finally:
                try:
                    session.close()
                finally:
                    if module is not None and writer is not None:
                        if module.write is not writer:raise RuntimeError('Manifest writer ownership changed')
                        module.write=original_write
    except BaseException as exc:
        report.update(status='failed',error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc())
        raise
    finally:
        report['complete_entry_wall_s']=time.perf_counter()-started
        report['finished_utc']=datetime.now(timezone.utc).isoformat()
        if session is not None:report['gpu_session']=session.report()
        report['frozen_sources_unchanged']=all(sha(p)==h for p,h in frozen.items())
        write_report(final_report,report)
    return code

if __name__=='__main__':raise SystemExit(main())

