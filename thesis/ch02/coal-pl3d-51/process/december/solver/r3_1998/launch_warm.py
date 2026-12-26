from prepare import *
import argparse
arg=argparse.ArgumentParser();arg.add_argument("name");arg.add_argument("dt",type=float);arg.add_argument("--base",default="source");arg.add_argument("--mode",default="acc");arg.add_argument("--limit",type=int,default=8);arg.add_argument("--trials",type=int,default=40);arg.add_argument("--fixed",type=float,default=0.);arg.add_argument("--extra",default="")
a=arg.parse_args()
src=A/a.base; info=read(src/'resume.json'); dt=a.dt
out=A/a.name;assert not out.exists()
script=P(info['entry']); assert sha(script)==info['entry_sha256']
tmp=A/'tmp';tmp.mkdir(exist_ok=True)
os.environ.update(TEMP=str(tmp),TMP=str(tmp),MPLCONFIGDIR=str(tmp))
sys.argv=[str(script),'--source',str(src),'--checkpoint','capture/checkpoint.npz','--output',str(out),'--max-dt',repr(max(dt,a.fixed)),'--tail-rate',repr(info['rate']),'--initial-dt',repr(dt)]
sys.path.insert(0,str(script.parent));sys.path.insert(0,str(A))
source=script.read_text('utf-8-sig')
snapshot=A/(a.name+'_driver.py.txt')
cpy(P(__file__).resolve(),snapshot)
codes=[snapshot,A/'warm_supply.py']
if 'direct' in a.mode:
    codes.append(A/'direct_front.py')
    source=source.replace('        coupling = GlobalizedFront(','''        import types, direct_front
        direct_front.install(output,types.SimpleNamespace(mode="alpha95"))
        coupling = GlobalizedFront(''')
if 'acc' in a.mode:
    codes.append(A/'anderson.py')
    source=source.replace('        controller.run()', '        import anderson\n        coupling.relaxation = 1.\n        anderson.install(locals())\n        controller.run()')
if a.extra:
    codes.append(A/(a.extra+'.py'))
    source=source.replace('        controller.run()',f'        import {a.extra}\n        {a.extra}.install(locals())\n        controller.run()')
source=source.replace('        controller.run()',f'''
        sim.fixedTmStp = {max(dt,a.fixed)!r}
        _old_record=coupling.record
        def _record(row):
            _old_record(row)
            if len(coupling.events)>={a.trials} or (output.parent/(output.name+'.stop')).exists():
                raise RuntimeError("Bounded probe. Map budget reached")
        coupling.record=_record
        controller.run()''')
assert 'output.relative_to(ROOT)' in source
source=source.replace('output.relative_to(ROOT)',f'output.relative_to(Path({str(A)!r}))')
source=source.replace('from ssd_v15.repairs import Composite', '''from ssd_v15.repairs import Composite
    import ssd_v15.repairs as repairs
    old_load=repairs.load
    def remap(fn,*args,**kwargs):
        mod=old_load(fn,*args,**kwargs)
        if fn=="pressure_supply.py":
            import warm_supply
            assert sha(Path(mod.__file__))=='9b823ccd738b66e0117cc5d33a3e9fced8f0a1d3dd3f6b15378e300073c26fed'
            mod.PressureSupply.solve=warm_supply.transform_pressure(mod.PressureSupply.solve,output)
        if fn=="evidence_spool.py":mod.SSD_ROOT=output.parent/"spool"
        return mod
    repairs.load=remap''')
pattern='            before = self.output_history.journal_count'
assert pattern in source
source=source.replace(pattern,pattern+f'''
            if before>={a.limit} and fr.time < requested_target-1e-9:
                raise RuntimeError("Bounded probe. Step budget reached")''')
source=source.replace('    frozen = {str(p):', ''.join('    sources.append(Path('+repr(str(c))+'))\n' for c in codes)+'    frozen = {str(p):')
write(A/(a.name+'_launch.json'),dict(args=sys.argv,original_sha256=sha(script),executed_sha256=hashlib.sha256(source.encode()).hexdigest(),pid=os.getpid(),io_redirected=True,controls=vars(a)))
(A/(a.name+'_entry.py.txt')).write_text(source,'utf8');os.chdir(A)
exec(compile(source,str(script),'exec'),{'__name__':'__main__','__file__':str(script)})
