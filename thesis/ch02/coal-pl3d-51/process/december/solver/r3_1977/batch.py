from prepare import *
jobs=[]
for c in sys.argv[1:]:
    d,name,dt,mode,ext,*rest=c.split(',')
    root=A.parent/f'r3_{d}'; assert root.name in ('r3_1977','r3_2073')
    with (root/(name+'.log')).open('xb') as log:
        cmd=[sys.executable,'-B','-u',str(root/'launch.py'),name,dt,'--mode',mode,'--trials','215','--limit','18','--extra',ext]
        if rest:cmd+=['--base',rest[0]]
        p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,cwd=root,creationflags=subprocess.CREATE_NO_WINDOW)
        print(root,name,p.pid,flush=True);jobs.append((root,name,p))
while jobs:
    for root,name,p in jobs.copy():
        if p.poll() is not None:
            print(root,name,p.returncode,flush=True);jobs.remove((root,name,p))
    if jobs:time.sleep(3)
