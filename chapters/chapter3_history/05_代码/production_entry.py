"""Validate all archived inputs, or explicitly rerun one production case."""
from pathlib import Path
import argparse, json, sys, dataclasses, hashlib
ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'05_代码/source_snapshot/research/b106_productivity_20261027'
DATA=ROOT/'04_数据'; OUT=ROOT/'07_核验与来源/产能复算'
sys.path.insert(0,str(SRC))
import case_input
from config import Config, with_section
from layer_props import load_layer_table

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',action='store_true');ap.add_argument('--case',default='u020');ap.add_argument('--mode',choices=['actual','infinite'],default='actual');args=ap.parse_args()
 OUT.mkdir(parents=True,exist_ok=True)
 rel=json.loads((DATA/'pl3d_final134/registry_relative.json').read_text('utf-8'))
 registry={'cases':[{'case_id':r['case_id'],'current_analysis':{'source_snapshot':str(ROOT/r['snapshot']),'source_snapshot_sha256':r['snapshot_sha256']}} for r in rel]}
 rp=OUT/'runtime_registry.json';rp.write_text(json.dumps(registry,ensure_ascii=False,indent=2),encoding='utf-8');case_input.REGISTRY=rp
 # Original loader validates original snapshot hash and every geometry/support array.
 for r in rel:case_input.load_case(r['case_id'],1,DATA/'proppant134')
 records=[]
 for p in sorted((DATA/'production134').glob('*/summary.json')):
  s=json.loads(p.read_text('utf-8'))
  for name,digest in s['code_sha256'].items():
   actual=hashlib.sha256((SRC/name).read_bytes()).hexdigest()
   if actual!=digest:raise ValueError(f'Source code differs: {name} {s["run"]}')
  records.append(s['run'])
 assert len(records)==268
 layer=DATA/'geology/layer_table_G1.csv';load_layer_table(Config(),layer)
 (OUT/'input_validation.json').write_text(json.dumps({'passed':True,'snapshots_and_proppant':len(rel),'production_code_records':len(records),'mode':'input validation only; no simulation started'},ensure_ascii=False,indent=2),encoding='utf-8')
 print('Validated 134 snapshot/proppant pairs and 268 production code records.')
 if not args.run:return
 if args.case not in {r['case_id'] for r in rel}:raise ValueError(args.case)
 import run_productivity as rpmod
 source=json.loads((DATA/f'production134/{args.case}_s1_{args.mode}/summary.json').read_text('utf-8'))
 cfg=Config()
 for k,v in source['config'].items():
  cfg=with_section(cfg,k,**v) if isinstance(v,dict) else dataclasses.replace(cfg,**{k:v})
 rpmod.load_layer_table=lambda cfg:load_layer_table(cfg,layer);rpmod.LAYER_TABLE=layer
 out=OUT/'runs'
 target=out/f'{args.case}_s1_{args.mode}'
 if (target/'summary.json').exists():raise FileExistsError(f'Completed rerun already exists: {target}; choose another output directory in a copy of this script.')
 result=rpmod.run_one(args.case,1,cfg,out,DATA/'proppant134')
 (OUT/f'{args.case}_{args.mode}_rerun_record.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
