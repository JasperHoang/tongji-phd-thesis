"""Full moving-front continuation with initial pressure set from a certified preceding outer map."""
from run2061 import *
setup()
from live_branch import snapshot,start
def run():
    names=sys.argv.pop(1).split(',')
    source=snapshot(names)
    src=inspect.getsource(start).replace('import bounded_controls as modifications','import warm_supply as modifications')
    ns=vars(sys.modules[start.__module__]).copy()
    ns['__file__']=__file__
    exec(src,ns)
    return ns['start'](source)
if __name__=='__main__':raise SystemExit(run())

