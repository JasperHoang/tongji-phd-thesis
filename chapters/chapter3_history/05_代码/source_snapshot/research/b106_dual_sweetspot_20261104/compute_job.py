"""Isolated, fingerprinted production jobs using the original numerical solver."""
from pathlib import Path
import os, sys, json, hashlib, dataclasses, logging, time, traceback
ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
# Apply only adapters whose complete-case comparison has been accepted locally.
approval=ROOT/'evidence/approved_acceleration.json'
if approval.exists() and len(sys.argv)>1:
    selected=json.loads(Path(sys.argv[1]).read_text('utf-8'))
    allowed=json.loads(approval.read_text('utf-8'))
    key='geo' if selected['kind']=='geo' else selected.get('mode','actual')
    for option in allowed.get(key,[]):os.environ[option]='1'
os.environ['B106_PROJECT'] = str(PROJECT)
os.environ['DSS_SWEETSPOT_CSV'] = str(ROOT/'working_scripts/dss_scripts/data/B106_layers_sweetspot.csv')
sys.path[:0] = [str(ROOT/'working_scripts/dss_scripts'), str(PROJECT/'research/b106_productivity_20261027')]
import numpy as np
import pandas as pd
from config import Config, MPA, DAY, with_section, to_dict
from layer_props import load_layer_table
from system import System
from model import build_model
import simulate as engine
import diagnostics as dg
import run_productivity as rp
import s3_geo_reference_scan as geo
if os.environ.get('DSS_SYMBOLIC_REUSE') == '1':
    import pardiso_reuse
    pardiso_reuse.install()
if os.environ.get('DSS_RECYCLED_LINEAR') == '1':
    import recycled_linear
    recycled_linear.install()
if os.environ.get('DSS_SHIFTED_LINEAR') == '1':
    import shifted_linear
    shifted_linear.install()

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def dump(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=float), encoding='utf-8')
    tmp.replace(p)

def main(job):
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    result = ROOT/'outputs/jobs'/job['id']/'row.json'
    table = ROOT/job['table']
    cfg = rp.apply_overrides(dataclasses.replace(Config(), mode=job.get('mode','infinite')), job.get('sets',[]))
    worker_bytes=Path(__file__).read_bytes();worker_digest=hashlib.sha256(worker_bytes).hexdigest()
    version_archive=ROOT/'evidence/worker_versions'/f'{worker_digest}.py'
    version_archive.parent.mkdir(parents=True,exist_ok=True)
    if not version_archive.exists():version_archive.write_bytes(worker_bytes)
    stamp = {'job':job, 'table_sha256':sha(table),
             'solver_sha256':{n:sha(rp.BASE_DIR/n) for n in rp.CODE}, 'worker_sha256':worker_digest,
             'worker_source_archive':str(version_archive.relative_to(ROOT))}
    stamp['thread_configuration']={k:os.environ.get(k) for k in ['MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']}
    stamp['symbolic_reuse'] = os.environ.get('DSS_SYMBOLIC_REUSE') == '1'
    if stamp['symbolic_reuse']:
        stamp['adapter_sha256'] = sha(ROOT/'pardiso_reuse.py')
    stamp['recycled_linear']=os.environ.get('DSS_RECYCLED_LINEAR')=='1'
    if stamp['recycled_linear']:
        stamp['linear_adapter_sha256']=sha(ROOT/'recycled_linear.py')
    stamp['shifted_linear']=os.environ.get('DSS_SHIFTED_LINEAR')=='1'
    if stamp['shifted_linear']:stamp['shifted_adapter_sha256']=sha(ROOT/'shifted_linear.py')
    dump(result.parent/'inputs.json', stamp)
    output = ROOT/'outputs'/job['batch']
    output.mkdir(parents=True, exist_ok=True)
    if job['kind'] == 'coupled':
        if job.get('registry'):
            import case_input
            case_input.REGISTRY=ROOT/job['registry']
            stamp['registry_sha256']=sha(case_input.REGISTRY)
            dump(result.parent/'inputs.json',stamp)
        rp.LAYER_TABLE = table
        rp.load_layer_table = lambda config: load_layer_table(config, table)
        from reuse_baseline import try_reuse
        reused=try_reuse(job,cfg,stamp)
        if reused is not None:
            reused.update(job_id=job['id'],batch=job['batch'],kind=job['kind'])
            dump(result.parent/'inputs.json',stamp);dump(result,reused)
            print(json.dumps(reused,ensure_ascii=False),flush=True)
            return
        captured = {}
        elapsed = 0.0
        accepted_steps = 0
        native_step = engine._step
        def capture(s, old, guess, dt, tol, nmax):
            nonlocal elapsed, accepted_steps
            tick=time.perf_counter()
            r = native_step(s, old, guess, dt, tol, nmax)
            if r[0] is not None:
                elapsed += dt
                accepted_steps+=1
                prog={'accepted_steps':accepted_steps,'day':elapsed/DAY,
                     'last_step_wall_s':time.perf_counter()-tick,'picard_iters':r[2]}
                if stamp['recycled_linear']:prog['linear_solver_counts']=recycled_linear.COUNTS
                if stamp['shifted_linear']:prog['shifted_solver_counts']=shifted_linear.COUNTS
                dump(result.parent/'progress.json',prog)
                for day in cfg.schedule.report_days if full else []:
                    if abs(elapsed-day*DAY) < 1e-5:
                        captured[float(day)] = r[0][:s.Nm].reshape(len(s.m.dz),len(s.m.dy),len(s.m.dx)).copy()
            return r
        full = job.get('capture',False)
        engine._step = capture
        try:
            row = rp.run_one(job['case'], job.get('scheme',1), cfg, output,
                             ROOT/job['proppant_dir'] if job.get('proppant_dir') else PROJECT/'research/b106_proppant_transport_20261026/outputs/batch134')
        finally:
            engine._step = native_step
        if full:
            assert sorted(captured) == list(cfg.schedule.report_days)
            np.savez_compressed(output/row['run']/'matrix_time_fields.npz',
                                D_matrix_Pa=np.array(list(captured.values())), snap_days=np.array(list(captured)))
    else:
        tab = load_layer_table(cfg, table)
        # All standard fractures have identical pore width and high conductivity.
        # Constant total stress keeps bookkeeping finite beyond the measured field;
        # it does not enter C_const or the controlling packed pore width.
        sig = lambda MD,X: np.full(np.broadcast_shapes(np.shape(MD),np.shape(X)),25e6)
        case = geo.reference_case(job['u'], job.get('h',2),job.get('L',30),sig)
        A = float(case.fracture.sum()*geo.HX*geo.HU)
        assert abs(A-job.get('h',2)*job.get('L',30)) < 1e-8
        b = build_model(case,tab,cfg)
        assert np.isfinite(b.model.fmap.w_pore_half).all()
        assert np.ptp(b.model.fmap.w_pore_half) < 1e-15
        s = System(b.model,cfg.schedule.dp_MPa*MPA)
        try:
            res=engine.simulate(s,cfg.schedule)
        finally:
            s.close()
        ts, rep=dg.production(res,cfg)
        lay, by, checks=dg.layers(b,s,res,tab,cfg)
        d=output/'layers';d.mkdir(exist_ok=True)
        label=f"u{job['u']:+06.1f}"
        lay.to_csv(d/f'{label}.csv',index=False,encoding='utf-8-sig')
        ts.to_csv(d/f'{label}_timeseries.csv',index=False,encoding='utf-8-sig')
        dump(d/f'{label}_summary.json',{'config':to_dict(cfg),'model':b.meta,'checks':checks,
             'report':rep,'mass_err':res.mass_err,'fm_err':res.fm_err,
             'max_lin_residual':float(res.lin_res.max()),'provenance':stamp})
        row={'u_c_m':job['u'],'MD_m':float(geo.c.to_MD(job['u'])),'status':'ok','A_ref_m2':A,
             **{f'NG_{k}_m3':v['Np_sc_m3'] for k,v in rep.items()},
             'NG_end_m3':rep['30d']['Np_sc_m3'],'g_end_m3_per_m2':rep['30d']['Np_sc_m3']/A,
             't_end':'30d','boundary_D_over_dp':checks['boundary_D_over_dp'],
             'mass_err':res.mass_err,'fm_err':res.fm_err,'runtime_s':res.runtime_s,
             'inflow_share_beyond_table':checks['inflow_share_beyond_table']}
    row.update(job_id=job['id'],batch=job['batch'],kind=job['kind'])
    if stamp['symbolic_reuse']:
        row['factorization_counts']=pardiso_reuse.COUNTS
    if stamp['recycled_linear']:
        row['linear_solver_counts']=recycled_linear.COUNTS
    if stamp['shifted_linear']:row['shifted_solver_counts']=shifted_linear.COUNTS
    dump(result,row)
    print(json.dumps(row,ensure_ascii=False),flush=True)

if __name__=='__main__':
    job=json.loads(Path(sys.argv[1]).read_text('utf-8'))
    try:
        main(job)
    except Exception as error:
        dump(ROOT/'outputs/jobs'/job['id']/'failure.json',{'error':repr(error),'traceback':traceback.format_exc()})
        raise
