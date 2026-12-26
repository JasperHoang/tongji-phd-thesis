"""Entry for the old-aperture moving-front initialization."""
from run2061 import *
setup()
from live_branch import snapshot,start
def run():
    names=sys.argv.pop(1).split(',')
    source=snapshot(names)
    src=inspect.getsource(start).replace('import bounded_controls as modifications','import direct_front as modifications')
    ns=vars(sys.modules[start.__module__]).copy()
    ns['__file__']=__file__
    exec(src,ns)
    return ns['start'](source)
if __name__=='__main__':raise SystemExit(run())

