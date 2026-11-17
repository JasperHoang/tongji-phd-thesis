"""Reuse a completed main run only after exact equality of all physical inputs.

Original numerical output files and their source fingerprints remain unmodified.
The separate provenance record names the requested contrast job and proves why
the existing computation applies. Changed u020 inputs fail equality and rerun.
"""
from pathlib import Path
import dataclasses,hashlib,json,shutil
import numpy as np

ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parents[1]

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def try_reuse(job,cfg,stamp):
    if not job.get('registry') or 'lambda+1.0' not in job['batch']:return None
    import case_input as ci
    from config import to_dict
    current_registry=ci.REGISTRY
    try:
        requested=ci.load_case(job['case'],job.get('scheme',1),ROOT/job['proppant_dir'])
        ci.REGISTRY=PROJECT/'research/b106_depth_sweep_134_20261011/sources_registry_134.json'
        original=ci.load_case(job['case'],job.get('scheme',1),PROJECT/'research/b106_proppant_transport_20261026/outputs/batch134')
    finally:ci.REGISTRY=current_registry
    fields={f.name:bool(np.array_equal(getattr(original,f.name),getattr(requested,f.name)))
            for f in dataclasses.fields(original) if f.name not in ['snapshot_sha256','proppant_file','proppant_sha256']}
    if not all(fields.values()):return None
    source_job='G1_'+job['case']+'_'+job['mode'];source_meta=ROOT/'outputs/jobs'/source_job
    if not (source_meta/'row.json').exists():return None
    row=json.loads((source_meta/'row.json').read_text('utf-8'))
    src=ROOT/'outputs/batch134_G1'/row['run'];summary=json.loads((src/'summary.json').read_text('utf-8'))
    assert row['status']=='ok' and summary['config']==json.loads(json.dumps(to_dict(cfg)))
    assert summary['inputs']['layer_table_sha256']==stamp['table_sha256']
    assert summary['code_sha256']==stamp['solver_sha256']
    assert summary['inputs']['snapshot_sha256']==original.snapshot_sha256
    assert summary['inputs']['proppant_sha256']==original.proppant_sha256
    if job.get('capture') and not (src/'matrix_time_fields.npz').exists():return None
    dst=ROOT/'outputs'/job['batch']/row['run']
    if dst.exists():raise RuntimeError(f'Refuse overwriting an existing contrast run: {dst}')
    shutil.copytree(src,dst)
    provenance={'execution_type':'verified_identical_input_reuse','source_job':source_job,
        'reuse_adapter_sha256':sha(__file__),
        'requested_job':job,'physical_input_exact_equality':fields,
        'source_snapshot_sha256':original.snapshot_sha256,'requested_snapshot_sha256':requested.snapshot_sha256,
        'source_proppant_sha256':original.proppant_sha256,'requested_proppant_sha256':requested.proppant_sha256,
        'same_config':True,'same_layer_table':True,'same_solver_source':True,
        'source_execution_inputs':json.loads((source_meta/'inputs.json').read_text('utf-8')),
        'copied_file_sha256':{p.name:sha(p) for p in src.iterdir() if p.is_file()},
        'note':'Numerical output files retain their original provenance. This is one computed baseline reused, not an independent replicate.'}
    (dst/'reuse_provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding='utf-8')
    stamp.update(execution_type='verified_identical_input_reuse',source_job=source_job,
                 reuse_adapter_sha256=sha(__file__),
                 reuse_proof=str((dst/'reuse_provenance.json').relative_to(ROOT)))
    row.update(computation_reused=True,reused_source_job=source_job)
    return row
