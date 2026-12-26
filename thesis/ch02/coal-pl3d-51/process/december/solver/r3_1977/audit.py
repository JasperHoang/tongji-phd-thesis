from prepare import *
from verify import verify
for branch in sys.argv[1:]:
    verify(A/branch)
    r=read(A/(branch+'_verified.json'))
    print(r['steps'][-1])
