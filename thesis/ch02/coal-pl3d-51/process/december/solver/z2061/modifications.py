"""Local opt-in solver controls. No field values, physical equations or tolerances change."""
import json
def install(out,args):
    if args.mode not in {'full_newton','alpha90','alpha80','alpha95','alpha100'}:raise ValueError(args.mode)
    from globalized_front import GlobalizedFront
    old=GlobalizedFront.__init__
    alpha=float(args.mode[5:])/100. if args.mode.startswith('alpha') else 1.
    assert 0<alpha<=1.
    def init(self,*a,**kw):
        kw['relaxation']=alpha
        return old(self,*a,**kw)
    GlobalizedFront.__init__=init

