"""Reuse the completed DS11 hydraulic check, with explicit historical scope.

This validates JSON/code fingerprints only. It does not rerun the hydraulic
verifier or read accepted-history NPZ files. Existing NPZ hashes in the contract
may be checked while the transport reader already reads those files.
"""
from pathlib import Path
import hashlib
import json
import os

DS11 = Path('G:/博士论文撰写/_模拟计算/B106_分层滤失_120s_20261111/practical_recovery_20261112/downstream_registry_v11')
SELECTED_SHA256 = '1b4b9b89cb8be41b9c10ad987c1feca81f26c2d63c1d6bd578620682658d84b7'
DS11_MANIFEST_SHA256 = '46e5869d60c7b402a295cedac98f810c12e9f154e678756c7e69c6c6e2a247f0'
SCHEMA = 'b106_ds11_verified_hydraulic_reference_v1'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path):
    return json.loads(Path(path).read_bytes())

def same_path(left, right):
    return os.path.normcase(str(Path(left).resolve())) == os.path.normcase(str(Path(right).resolve()))

def canonical_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode('utf-8')).hexdigest()

def checked_file(record):
    path=Path(record['path'])
    if path.suffix.lower()=='.npz':
        raise ValueError('NPZ must not be independently reread by the historical-verification helper')
    if sha(path)!=record['sha256']:
        raise ValueError('Historical verification reference changed: '+str(path))
    return path

def load_verified(directory, expected_time, case_id, contract_path):
    directory=Path(directory)
    contract=read(contract_path)
    if contract.get('schema')!=SCHEMA or contract.get('case_id')!=case_id:
        raise ValueError('Verification contract schema or case differs')
    if expected_time!=120. or contract.get('expected_time_s')!=120.:
        raise ValueError('Historical verification reference is only for the actual 120 s cohort')
    if not same_path(contract['hydraulic_directory'],directory):
        raise ValueError('Verification contract hydraulic directory differs')
    selected_path=checked_file(contract['selected_registry'])
    if not same_path(selected_path,DS11/'selected_input_registry.json') or contract['selected_registry']['sha256']!=SELECTED_SHA256:
        raise ValueError('Contract does not reference the final DS11 hydraulic selection')
    selected=read(selected_path)
    cases=selected['cases']
    if sorted(c['case_id'] for c in cases)!=[f'u{i:03}' for i in range(134)]:
        raise ValueError('Final hydraulic selection is not exactly all 134 original positions')
    case=next(c for c in cases if c['case_id']==case_id)
    row=case['selection'];validation=row['source_validation']
    if row.get('eligible_120s') is not True or validation.get('passed') is not True:
        raise ValueError('Selected hydraulic source was not previously qualified')
    if not same_path(row['selected_output'],directory):
        raise ValueError('Final selected hydraulic source differs')
    if canonical_sha(validation['sources'])!=contract['source_validation_map_sha256']:
        raise ValueError('Previously verified source map differs')
    eligibility_path=checked_file(contract['hydraulic_eligibility'])
    if not same_path(eligibility_path,DS11/'hydraulic_eligibility.json'):
        raise ValueError('Eligibility is not the DS11 final cohort')
    eligibility=read(eligibility_path)
    if eligibility.get('all_134_hydraulic_eligible') is not True or eligibility.get('selected_registry_sha256')!=SELECTED_SHA256:
        raise ValueError('Historical eligibility does not bind the final selected registry')
    if sorted(c['case_id'] for c in eligibility['cases'])!=[f'u{i:03}' for i in range(134)]:
        raise ValueError('Historical eligibility IDs differ')
    if next(c for c in eligibility['cases'] if c['case_id']==case_id).get('hydraulic_eligible') is not True:
        raise ValueError('Case was not hydraulically eligible')
    for pin in contract['non_npz_source_pins']:
        checked_file(pin)
        if validation['sources'].get(pin['path'])!=pin['sha256']:
            raise ValueError('Non-NPZ source fingerprint is not in the final validated source map')
    required={str(Path(row['selected_config_path']).resolve()),str(Path(row['selected_summary_path']).resolve()),
              str((directory/'accepted_history/index.json').resolve())}
    if not required.issubset({str(Path(p['path']).resolve()) for p in contract['non_npz_source_pins']}):
        raise ValueError('Missing config, summary or accepted-index fingerprint')
    config=read(row['selected_config_path'])
    if config.get('final_time_s')!=120. or config.get('injection_rate_m3_s')!=.025:
        raise ValueError('Hydraulic physical duration/rate changed')
    report_path=checked_file(contract['prior_hydraulic_reverification'])
    if not same_path(report_path,DS11/'transport'/case_id/'hydraulic_reverification.json'):
        raise ValueError('Historical hydraulic revalidation report does not belong to this case')
    report=read(report_path)
    if report.get('passed') is not True or report.get('time_s')!=120.:
        raise ValueError('Historical hydraulic check did not pass at 120 s')
    manifest_path=checked_file(contract['prior_implementation_manifest'])
    if not same_path(manifest_path,DS11/'implementation_manifest.json') or contract['prior_implementation_manifest']['sha256']!=DS11_MANIFEST_SHA256:
        raise ValueError('Prior verifier implementation differs')
    implementation=read(manifest_path)
    known_code={str((DS11/p['path']).resolve()):p['sha256'] for p in implementation['code']}
    for pin in contract['prior_verifier_code_pins']:
        path=checked_file(pin)
        if known_code.get(str(path.resolve()))!=pin['sha256']:
            raise ValueError('Prior verifier code is not in the original frozen implementation')
    index=read(directory/'accepted_history/index.json')
    if report.get('accepted_states')!=len(index['steps']) or float(index['steps'][-1]['time_s'])!=120.:
        raise ValueError('Historical accepted-state coverage differs')
    accepted_folder=directory/'accepted_history'
    for name,expected_sha in contract['accepted_npz_sha256_from_existing_source_map'].items():
        if Path(name).name!=name or validation['sources'].get(str(accepted_folder/name))!=expected_sha:
            raise ValueError('Existing accepted-NPZ fingerprint was changed or invented')
    if contract.get('fresh_hydraulic_verification') is not False:
        raise ValueError('This reference must not be labelled as a fresh hydraulic verification')
    return report
