"""Snapshot only the source and input files used by this chapter, with hashes."""
from pathlib import Path
import json,hashlib,shutil,sys,platform,importlib.metadata
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parents[1]
DEST=ROOT/'archive/reproducibility';DEST.mkdir(exist_ok=True)
rows=[]
def copy(src,rel):
    src=Path(src).resolve();dst=DEST/rel
    if not src.is_file():raise FileNotFoundError(src)
    digest=hashlib.sha256(src.read_bytes()).hexdigest()
    dst.parent.mkdir(parents=True,exist_ok=True)
    if not dst.exists():shutil.copy2(src,dst)
    elif hashlib.sha256(dst.read_bytes()).hexdigest()!=digest:
        raise ValueError(f'Archived input changed: {src}')
    rows.append({'source':str(src),'archived_relative':str(rel),'sha256':digest,'bytes':src.stat().st_size})

for directory in ['single_fracture','research/b106_productivity_20261027','research/b106_proppant_transport_20261026']:
    for p in (PROJECT/directory).iterdir():
        if p.is_file() and p.suffix in {'.py','.md','.txt','.toml'}:copy(p,Path('source')/p.relative_to(PROJECT))
    for sub in ['vendor','data']:
        for p in (PROJECT/directory/sub).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts and p.suffix not in {'.pyc','.nbi','.nbc'}:
                copy(p,Path('source')/p.relative_to(PROJECT))

for folder in ['research/b106_consistent_front_20261009/patch_v6','research/b106_robustness_20261008/domain']:
    for p in (PROJECT/folder).glob('*.py'):
        copy(p,Path('source')/p.relative_to(PROJECT))
registry_path=PROJECT/'research/b106_depth_sweep_134_20261011/sources_registry_134.json'
copy(registry_path,Path('inputs/sources_registry_134_original.json'))
registry=json.loads(registry_path.read_text('utf-8'))
geology_inputs=set()
for record in registry['cases']:
    cid=record['case_id'];snap=Path(record['current_analysis']['source_snapshot'])
    copy(snap,Path('inputs/fractures')/cid/snap.name)
    for name in ['config.json','summary.json','validation.json','coordinate_metadata.json','geology_metadata.json','history.csv','run_provenance.json']:
        p=snap.parent/name
        if p.exists():copy(p,Path('inputs/fractures')/cid/name)
    config=json.loads((snap.parent/'config.json').read_text('utf-8'))
    def paths(obj):
        if isinstance(obj,dict):
            for k,v in obj.items():
                if k.endswith('_file') and isinstance(v,str) and Path(v).is_file():geology_inputs.add(Path(v).resolve())
                else:paths(v)
        elif isinstance(obj,list):
            for v in obj:paths(v)
    paths(config)
for p in sorted(geology_inputs):copy(p,Path('inputs/geology')/p.relative_to(PROJECT))
prop=PROJECT/'research/b106_proppant_transport_20261026/outputs/batch134'
for p in prop.rglob('*'):
    if p.is_file():copy(p,Path('inputs/proppant_main134')/p.relative_to(prop))
g0=PROJECT/'research/b106_productivity_20261027/outputs/batch134_base'
for p in g0.rglob('*'):
    if p.is_file():copy(p,Path('prior_results/G0_134_actual_infinite')/p.relative_to(g0))
for rel in ['research/b106_chapter2_coupled_revision_20261102/evidence/all_134_verified.csv',
            'research/b106_chapter2_production_figures_20261103/build_docx.py']:
    copy(PROJECT/rel,Path('source')/rel)
(DEST/'source_input_manifest.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
packages={}
for name in ['numpy','scipy','pandas','matplotlib','pypardiso','numba','shapely','python-docx','lxml','psutil']:
    try:packages[name]=importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:packages[name]=None
runtime={'python':sys.version,'executable':sys.executable,'platform':platform.platform(),'packages':packages}
(DEST/'analysis_runtime.json').write_text(json.dumps(runtime,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'files':len(rows),'bytes':sum(r['bytes'] for r in rows),'geology_source_files':len(geology_inputs),'destination':str(DEST)},ensure_ascii=False))
