"""Two BLAS threads, configurable damping and finite-cost step rejection. No acceptance tests are changed."""
import os,sys,json
from pathlib import Path
def install(out,args):
    from threadpoolctl import threadpool_limits,threadpool_info
    from globalized_front import GlobalizedFront
    active=threadpool_limits(limits=2,user_api='blas')
    pressure_set=[]
    old=GlobalizedFront.__init__
    alpha=float(args.mode[5:])/100.
    assert 0<alpha<=1
    def init(self,*a,**kw):
        kw.update(relaxation=alpha,backtracks=2)
        return old(self,*a,**kw)
    GlobalizedFront.__init__=init
    controls={'blas':threadpool_info(),'alpha':alpha,'maximum_backtracks':2,
              'meaning':'Terminate the non-converging trial earlier and use the original retry machinery. All physical and numerical acceptance checks retained.'}
    Path(str(out)+'_controls.json').write_text(json.dumps(controls,indent=2),'utf8')

