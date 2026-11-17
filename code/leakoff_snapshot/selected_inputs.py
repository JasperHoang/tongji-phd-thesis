"""Use the exact completed DS11 hydraulic cohort; no dynamic resolver or NPZ scan."""
from pathlib import Path
import copy
import json
import hashlib
from verified_hydraulic_reuse import DS11,SELECTED_SHA256,checked_file,same_path

ROOT=Path(__file__).resolve().parents[1]
ORIGINAL=ROOT.parents[1]/'formal134_run_20261112'
RECOVERY=ROOT.parent
SELECTION=ROOT/'inputs/final_hydraulic_selected_registry.json'
ELIGIBILITY=ROOT/'inputs/final_hydraulic_eligibility.json'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_bytes())
def validate_ids(rows):
    if sorted(row['case_id'] for row in rows)!=[f'u{i:03}' for i in range(134)]:
        raise ValueError('Exactly the original 134 unique IDs are required')
def original_registry():
    value=read(ORIGINAL/'registry.json')
    value['cases']=[dict(c,case=c['case_id'],position=c['case_id']) for c in value['cases']]
    validate_ids(value['cases'])
    return value

def preflight():
    if sha(SELECTION)!=SELECTED_SHA256 or sha(DS11/'selected_input_registry.json')!=SELECTED_SHA256:
        raise ValueError('Frozen final hydraulic registry differs')
    if sha(ELIGIBILITY)!=sha(DS11/'hydraulic_eligibility.json'):
        raise ValueError('Historical hydraulic eligibility differs')
    selected=read(SELECTION);eligible=read(ELIGIBILITY)
    validate_ids(selected['cases']);validate_ids(eligible['cases'])
    if eligible.get('all_134_hydraulic_eligible') is not True or eligible.get('selected_registry_sha256')!=SELECTED_SHA256:
        raise ValueError('Historical all-134 hydraulic eligibility does not bind the frozen registry')
    if not all(c.get('hydraulic_eligible') is True for c in eligible['cases']):
        raise ValueError('Historical hydraulic case gate was not passed')
    if sha(selected['selection_source'])!=selected['source_registry_sha256']:
        raise ValueError('Authoritative hydraulic source ownership changed after final selection')
    return selected,eligible

def load_selection():return preflight()[0]
def selection_ready(value):
    validate_ids(value['cases'])
    return value['case_count']==134 and value['source_registry_sha256']=='fe8735011ee1285ba00ccc4bb014af82592f4fffb226e04f54d9d472a3fb6034'
def selected_registry(value):
    if not selection_ready(value):raise ValueError('Frozen selection is incomplete')
    return value

def contract_path(cid):return ROOT/'inputs/hydraulic_contracts'/f'{cid}.json'

def confirm_sources(record):
    contract=read(contract_path(record['case_id']))
    if contract['case_id']!=record['case_id'] or contract['selected_registry']['sha256']!=SELECTED_SHA256:
        raise ValueError('Historical verification contract is not this selected case')
    if not same_path(contract['hydraulic_directory'],record['hydraulic_directory']):
        raise ValueError('Transport selected hydraulic directory differs')
    for pin in contract['non_npz_source_pins']:checked_file(pin)

def selected_gate(case):
    eligible=read(ELIGIBILITY)
    record=copy.deepcopy(next(c for c in eligible['cases'] if c['case_id']==case['case_id']))
    if not same_path(record['hydraulic_directory'],case['selection']['selected_output']):
        raise ValueError('Frozen selected source and original eligible source differ')
    confirm_sources(record)
    return record

def publish_selected(destination):
    preflight()
    with Path(destination).open('xb') as stream:stream.write(SELECTION.read_bytes())
    if sha(destination)!=SELECTED_SHA256:raise ValueError('Selected registry copy differs')

def publish_eligibility(destination):
    preflight()
    with Path(destination).open('xb') as stream:stream.write(ELIGIBILITY.read_bytes())
    if sha(destination)!=sha(ELIGIBILITY):raise ValueError('Hydraulic eligibility copy differs')
