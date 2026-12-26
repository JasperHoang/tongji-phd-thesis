from data import *
parents={}
for d in DEPTHS:
    if d==1965:continue
    f,v,e,ok=approved(d)
    if ok:continue
    assert abs(v-3.6)>1e-9
    parents[str(d)]=dict(file=str(f),sha256=sha(f),added_m3=v,parent_error=e)
    print(d,v,f.parents[2].name)
for label in sys.argv[1:]:
    out=W/'supplement'/label;out.mkdir(exist_ok=False)
    write(out/'parents.json',parents)

