"""Revalidate real terminal data after the known missing-version metadata error.

Never synthesize execution.json or a successful solver exit. A separate
postprocessing record is issued only after native and independent validation.
The original summary and traceback are retained; numerical arrays are immutable.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
PROJECT=Path('G:/thesis_code/Fortran转Python_sr311')
KIND='terminal_metadata_revalidation'
METADATA_FIELDS=('solver_commit','coordinates','seed_checks')
VARIANTS={'wet_area_face_direct_continuation_v24':'wet_coupled_v24',
          'wet_area_face_cycle_continuation_v26':'cycle_wet_v26'}


def read(path):return json.loads(path.read_text('utf-8-sig'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),'utf-8')
    temporary.replace(path)


def stderr_path(run):
    return run.parent/(run.name.split('_')[0]+'.stderr.log')


def repairable(run):
    """Only this exact post-validation metadata failure is eligible."""
    try:
        if (run/'execution.json').exists() or (run/'postprocessing_completion.json').exists():return False
        if (run/'failure.json').exists():return False
        summary=read(run/'results/summary.json')
        manifest=read(run/'continuation_manifest.json')
        if manifest['mode'] not in VARIANTS:return False
        if summary.get('reached_final_time') is not True or summary.get('failure') is not None:return False
        if abs(summary['final']['elapsed_from_seed_s']-120.)>1.e-8:return False
        with stderr_path(run).open('rb') as stream:
            stream.seek(max(0,stderr_path(run).stat().st_size-16000))
            tail=stream.read().decode('utf-8',errors='replace')
        return "KeyError: 'solver_commit'" in tail and 'validate_results.py' in tail
    except (OSError,ValueError,KeyError,TypeError):return False


def restore_summary(summary,provenance,coordinates,seed_checks):
    commit=provenance['solver_commit']
    if not isinstance(commit,str) or not re.fullmatch('[0-9a-f]{40}',commit):
        raise ValueError('Invalid launch-time solver version')
    metadata={'solver_commit':commit,'coordinates':coordinates,'seed_checks':seed_checks}
    for key,value in metadata.items():
        if key in summary and summary[key]!=value:raise ValueError('Conflicting metadata: '+key)
    return {**summary,**metadata}


def finalize(run):
    import psutil
    run=run.resolve();run.relative_to(ROOT.resolve())
    if not repairable(run):raise ValueError('Not the supported terminal metadata failure')
    manifest=read(run/'continuation_manifest.json')
    try:
        cmd=psutil.Process(manifest['pid']).cmdline()
    except psutil.NoSuchProcess:cmd=[]
    if '--output' in cmd and Path(cmd[cmd.index('--output')+1]).resolve()==run:
        raise ValueError('Solver is still active; leave it untouched')
    assert all(Path(p).is_file() and sha(Path(p))==h for p,h in manifest['sources_sha256'].items())
    recovery=run/'postprocessing_recovery';recovery.mkdir(exist_ok=True)
    summary_path=run/'results/summary.json';before_path=recovery/'summary_before.json'
    if not before_path.exists():before_path.write_bytes(summary_path.read_bytes())
    before=read(before_path);provenance_path=run/'results/run_provenance.json'
    provenance=read(provenance_path)
    assert all(sha(Path(row['snapshot_path']))==row['sha256'] for row in provenance['code_files'])
    validator_record=next(row for row in provenance['code_files'] if Path(row['path']).name=='validate_results.py')
    validator_path=Path(validator_record['path'])
    assert sha(validator_path)==validator_record['sha256']
    metadata_paths=[run/'results/coordinate_metadata.json',run/'results/seed_checks.json']
    copied=read(run/'prefix_certificate.json')['copied_source_files']
    for path in metadata_paths:
        matching=[(Path(p),h) for p,h in copied.items() if Path(p).name==path.name]
        assert len(matching)==1 and sha(matching[0][0])==matching[0][1]==sha(path)
    corrected=restore_summary(before,provenance,read(metadata_paths[0]),read(metadata_paths[1]))
    current=read(summary_path)
    assert {k:v for k,v in current.items() if k not in METADATA_FIELDS}=={k:v for k,v in before.items() if k not in METADATA_FIELDS}
    assert all(current[k]==corrected[k] for k in METADATA_FIELDS if k in current)
    preserved=[*(run/'results').glob('*.npz'),*(run/'capture').rglob('*.npz'),
               *(run/'capture').rglob('*schema.json'),run/'results/history.csv',
               run/'coupled_acceptance.jsonl',run/'patch_evidence/accepted_supply_guard/accepted_supply.jsonl']
    untouched={str(p.resolve()):sha(p) for p in preserved}
    copied_stderr=recovery/'original_solver_stderr.log'
    if not copied_stderr.exists():copied_stderr.write_bytes(stderr_path(run).read_bytes())
    write(summary_path,corrected)
    sys.path.insert(0,str(PROJECT/'single_fracture'))
    spec=importlib.util.spec_from_file_location('terminal_original_validator',validator_path)
    validator=importlib.util.module_from_spec(spec);spec.loader.exec_module(validator)
    validation=validator.validate(run/'results')
    write(run/'results/validation.json',validation)
    if validation['passed'] is not True:
        raise ValueError('Native validation rejected: '+str([k for k,v in validation['checks'].items() if not v][:8]))
    variant=ROOT/'code'/VARIANTS[manifest['mode']]
    sys.path.insert(0,str(variant))
    spec=importlib.util.spec_from_file_location('terminal_independent_audit',variant/'audit_full_continuation.py')
    audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
    report=audit.audit(run,True)
    write(run/'independent_continuation_audit.json',report)
    if report['passed'] is not True:raise ValueError('Independent audit rejected: '+str(report['errors'][:4]))
    assert all(sha(Path(p))==h for p,h in untouched.items())
    assert all(sha(Path(p))==h for p,h in manifest['sources_sha256'].items())
    files=[summary_path,before_path,provenance_path,copied_stderr,validator_path,*metadata_paths,
           run/'prefix_certificate.json',
           run/'results/validation.json',run/'independent_continuation_audit.json',
           run/'continuation_manifest.json',Path(__file__)]
    bound={**untouched,**{str(p.resolve()):sha(p) for p in files}}
    completion={'kind':KIND,'passed':True,'return_code':0,
        'return_code_scope':'separate postprocessing validation; not the solver process exit',
        'original_solver_successful_exit_claimed':False,'original_execution_record_created':False,
        'physical_arrays_modified':False,'summary_fields_added':list(METADATA_FIELDS),
        'native_reached_target':True,'native_validation_passed':True,'sources_unchanged':True,
        'elapsed_from_seed_s':report['elapsed_from_original_seed_s'],
        'finished_utc':datetime.now(timezone.utc).isoformat(),'run':str(run),
        'bound_files_sha256':bound,'independent_audit':str(run/'independent_continuation_audit.json')}
    write(run/'postprocessing_completion.json',completion)
    return {'run':str(run),'passed':True,'independent_check_count':report['check_count'],
            'accepted_tail_steps':report['accepted_tail_steps_independently_checked'],
            'minimum_raw_pressure_pa':report['minimum_raw_tail_pressure_pa'],
            'maximum_step_mass_error':report['maximum_raw_step_mass_relative_error']}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args()
    try:
        result=finalize(args.run)
        print(json.dumps(result,ensure_ascii=False),flush=True)
        return 0
    except Exception as error:
        result={'passed':False,'error':repr(error),'traceback':traceback.format_exc()}
        folder=args.run/'postprocessing_recovery'
        if folder.exists():write(folder/'failure.json',result)
        print(json.dumps(result,ensure_ascii=False),flush=True)
        return 1


if __name__=='__main__':raise SystemExit(main())
