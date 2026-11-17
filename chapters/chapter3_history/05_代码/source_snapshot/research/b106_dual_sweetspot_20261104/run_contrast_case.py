"""Task-local stress contrast adapter; original PL3D source remains unchanged."""
from pathlib import Path
import sys, json, types, argparse, hashlib, shutil, ast, importlib.util
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]/'single_fracture'))
import geology_factory
native_load=geology_factory.load_geology
EXT_SOURCE=ROOT.parents[1]/'research/b106_robustness_20261008/domain/extended_geology.py'

def load_original(config,config_path=None):
    if config.get('geology',{}).get('provider')=='b106_bottom_hold_extended_parent_experiment':
        spec=importlib.util.spec_from_file_location('b106_historical_bottom_extension',EXT_SOURCE)
        mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
        return mod.ExtendedB106Geology(config,config_path)
    return native_load(config,config_path)

def load_contrast(config,config_path=None):
    obj=load_original(config,config_path)
    exp=config['contrast_experiment']
    lam,ref=float(exp['lambda']),float(exp['reference_MPa'])
    original=obj.vector_fields
    metadata=obj.metadata
    def vector(self,x,y):
        out=original(x,y)
        if lam != 1.0:
            base=out['stress_baseline_pa']
            scaled=ref*1e6+lam*(base-ref*1e6)
            out['stress_pa']=out['stress_pa']-base+scaled
            out['stress_baseline_pa']=scaled
        if np.any(out['stress_pa']<=0):raise ValueError('Nonpositive transformed stress')
        return out
    def meta(self):
        m=metadata();m['contrast_experiment']=exp
        m['stress_rule']='reference + lambda*(baseline-reference) + unchanged frozen residual'
        return m
    obj.vector_fields=types.MethodType(vector,obj)
    obj.metadata=types.MethodType(meta,obj)
    return obj

geology_factory.load_geology=load_contrast
import run as runner

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--scheme',choices=['implicit','explicit_native','explicit_distance_v6']);a=ap.parse_args()
    config=json.loads(a.config.read_text('utf-8'))
    a.scheme=a.scheme or config['contrast_experiment'].get('numerical_scheme','explicit_distance_v6')
    a.out.mkdir(parents=True,exist_ok=True)
    meta=a.out.parent.parent/'adapter_records'/a.out.name
    meta.mkdir(parents=True,exist_ok=True)
    shutil.copy2(__file__,meta/'contrast_adapter_source.py')
    repair=None;native_run=runner.ExportController.run;native_output=runner.ExportController.output
    accepted=[];dependencies={}
    if config.get('geology',{}).get('provider')=='b106_bottom_hold_extended_parent_experiment':
        shutil.copy2(EXT_SOURCE,meta/'historical_extended_geology.py')
        dependencies['historical_extended_geology.py']=hashlib.sha256(EXT_SOURCE.read_bytes()).hexdigest()
    if a.scheme.startswith('explicit'):
        source=Path(runner.__file__).read_text('utf-8')
        needle='    sim.frontAdvancing = "implicit"\n'
        if source.count(needle)!=1:raise ValueError('Pinned front-scheme assignment changed')
        variant=source.replace(needle,'    sim.frontAdvancing = "explicit"\n')
        (meta/'effective_run.py').write_text(variant,encoding='utf-8')
        funcs=[x for x in ast.parse(variant).body if isinstance(x,ast.FunctionDef) and x.name=='_run_case']
        namespace={};exec(compile(ast.Module(body=funcs,type_ignores=[]),str(meta/'effective_run.py'),'exec'),runner.__dict__,namespace)
        runner._run_case=namespace['_run_case']
    if a.scheme=='explicit_distance_v6':
        patchdir=ROOT.parents[1]/'research/b106_consistent_front_20261009/patch_v6'
        spec=importlib.util.spec_from_file_location('b106_repair_v6',patchdir/'repairs.py')
        repair=importlib.util.module_from_spec(spec);sys.modules[spec.name]=repair;spec.loader.exec_module(repair)
        target=meta/'repair_sources';target.mkdir(exist_ok=True)
        for name in ['repairs.py',*repair.SOURCE_DEPENDENCIES]:
            shutil.copy2(patchdir/name,target/name);dependencies[name]=hashlib.sha256((target/name).read_bytes()).hexdigest()
        def repaired_run(self,*args,**kwargs):
            if not hasattr(self,'front_state_guard') or not hasattr(self,'scheduled_time_steps'):raise RuntimeError('Native guards absent')
            patch=repair.install_repair('stock_distance_split',a.out/'patch_evidence')
            try:return native_run(self,*args,**kwargs)
            finally:patch.uninstall()
        runner.ExportController.run=repaired_run
    def observed_output(self,fr):
        native_output(self,fr)
        ids=np.asarray(fr.EltCrack,dtype=int)
        row={'time_s':float(fr.time),'min_fluid_MPa':float(np.min(fr.pFluid[ids]))/1e6,
             'max_abs_net_MPa':float(np.max(np.abs(fr.pNet[ids])))/1e6,
             'negative_fluid_cells':int((fr.pFluid[ids]<0).sum())}
        # Remove discarded rollback branches exactly like the native accepted history.
        while accepted and accepted[-1]['time_s']>=row['time_s']-1e-9:accepted.pop()
        accepted.append(row)
        (a.out/'accepted_pressure.json').write_text(json.dumps(accepted,indent=2),encoding='utf-8')
    runner.ExportController.output=observed_output
    (meta/'contrast_adapter_provenance.json').write_text(json.dumps({
        'adapter_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'native_run_sha256':hashlib.sha256(Path(runner.__file__).read_bytes()).hexdigest(),
        'front_advancing':a.scheme,'repair_dependencies_sha256':dependencies,
        'comparison_scope':'Hold the selected numerical scheme fixed across all lambda values within each injection depth; compare every lambda=1 to its historical variant before attribution.'
    },ensure_ascii=False,indent=2),encoding='utf-8')
    try:
        runner.run_case(a.config.resolve(),a.out.resolve())
        from validate_results import validate
        result=validate(a.out.resolve())
        if not result['passed']:raise RuntimeError('PL3D saved-state verification failed')
    finally:
        runner.ExportController.run=native_run;runner.ExportController.output=native_output
