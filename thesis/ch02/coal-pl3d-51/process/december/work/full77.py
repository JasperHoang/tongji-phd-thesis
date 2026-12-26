"""Re-evaluate every single-cell U1 integral on the accepted full traversal(s)."""
from pathlib import Path as P
import sys,json
W=P(__file__).resolve().parents[1]
A=W/'solver/r3_1977'
source=A/'audits/check_transition_u1.py'
src=source.read_text(encoding='utf8').split('    out=A/')[0]
src=src.replace("A=P(__file__).resolve().parents[1]","A=A")
src=src.replace('def one(m):','def one(m,key,r):').replace("(key,r),=read(m/'native_transition_evidence.json').items();","")
src=src+'    return result\n'
exec(compile(src,str(source)+'[independent per-cell integrals]','exec'),globals())
def certify(branch):
    root=A/branch
    reports=[]
    for state in sorted(root.glob('accepted_step_*')):
        maps=root/('step_'+state.name[-3:])/'native_outer'
        last=sorted(maps.glob('map_*/fresh_map_inputs.npz'))[-1].parent
        filename=last/'native_transition_evidence.json'
        if not filename.exists():continue
        for key,row in read(filename).items():
            assert row['all_slabs'][:len(row['old_slabs'])]==row['old_slabs']
            z=one(last,key,row)
            assert z['physical_step_committed']
            reports.append(dict(**z,arrival_pieces_before=len(row['old_slabs']),arrival_pieces_after=len(row['all_slabs'])))
    assert reports
    (W/'work'/('full77_'+branch+'.json')).write_text(json.dumps(reports,indent=2),'utf8')
    print([(r['parent'],r['native_volume_m3'],r['arrival_pieces_after']) for r in reports])
if __name__=='__main__':certify(sys.argv[1])

