"""Repeat only native result validation on disposable copied files to locate any cast warning."""
from resume73 import ROOT as W,S,P,sys,sha,read,write
import warnings,traceback,shutil,tempfile,ast
run=W/'strict'
src=run/'results'
vals=read(src/'validation.json')
manifest=read(run/'continuation_manifest.json')
code=(W/'strict_entry.py.txt').read_text('utf8')
project=P(next(n.value.args[0].value for n in ast.parse(code).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)=='PROJECT'))
sys.path[:0]=[str(S/'code/accelerated_volume_v67'),str(project/'single_fracture'),str(S/'code')]
seen=[]
def record(message,category,filename,lineno,file=None,line=None):
    seen.append(dict(message=str(message),category=category.__name__,source=filename,lineno=lineno,
        trace=[dict(file=s.filename,function=s.name,line=s.lineno,text=s.line) for s in traceback.extract_stack(limit=14)[:-1]]))
before={p.name:sha(p) for p in src.iterdir() if p.is_file()}
with tempfile.TemporaryDirectory(prefix='native_replay_',dir=W/'tmp') as directory:
    tmp=P(directory)/'results'
    shutil.copytree(src,tmp)
    with warnings.catch_warnings():
        warnings.showwarning=record
        warnings.filterwarnings('always',category=RuntimeWarning)
        from validate_variable_results import validate
        script=P(sys.modules['validate_variable_results'].__file__)
        assert sha(script)==manifest['sources_sha256'][str(script)]
        result=validate(tmp)
assert before=={p.name:sha(p) for p in src.iterdir() if p.is_file()}
assert vals['passed'] and result['passed'] and result['checks']==vals['checks'] and result['max_mass_relative_error_recomputed']==vals['max_mass_relative_error_recomputed']
warn=[e for e in seen if e['category']=='RuntimeWarning' and 'invalid value encountered in cast' in e['message']]
out=dict(validation_repeated=True,accepted_source_files_unchanged=True,checks_all_identical=True,checks=len(vals['checks']),
    native_validator_passed=True,cast_warning_count=len(warn),cast_warnings=warn)
write(W/'native_validation_replay.json',out)
print('native checks',out['checks'],'identical; cast warnings',len(warn))
if warn:
    for x in warn[0]['trace'][-8:]:print(x['function'],x['line'],x['text'])
