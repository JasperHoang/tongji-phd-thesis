"""Compare two independently accepted histories at the common final time on the original 1977 m mesh."""
from front51 import *
import os
from shapely import Polygon
def compare():
    orig=W/'solver/r3_1977'
    alt=W/'solver/r3_1977alt/complete715'
    q=read(orig/'qualified.json')
    paths=[P(q['full_state']['path']),alt/'accepted_step_001/actual_native_candidate.npz']
    out=[]
    a=read(P(q['independent_terminal_audit']));other=next(f for f in alt.glob('audit*.json') if read(f).get('terminal_qualified',False))
    geo=[]
    for path,aud in zip(paths,[a,read(other)]):
        assert aud['passed'] and aud['require_terminal'] and aud['terminal_qualified'] and aud['original_nine_independently_replayed'] and aud['seed_whole_history_independently_replayed']
        assert abs(aud['actual_added_volume_m3']-3.6)<1.e-10 and aud['checkpoint_sha256']==sha(path)
        fr=decode(path);g=asgrid(fr,1977)
        component_check(path,fr,aud);assert geometry_audit(g)['passed']
        loops=rings(g['front_segments_m']);assert len(loops)==1
        poly=Polygon(loops[0]);assert poly.is_valid
        geo.append(poly)
        assert sha(path.parent/'config.json')==sha(paths[0].parent/'config.json') or read(path.parent/'config.json')==read(paths[0].parent/'config.json')
        history=path.parent/'accepted_history.csv'
        prefix=(orig/'source/results/history.csv').read_bytes()
        assert history.read_bytes().startswith(prefix)
        rows=list(csv.DictReader(history.open(encoding='utf-8-sig')))
        times=[float(r['time_s']) for r in rows[571:]]
        assert np.all(np.diff(times)>0)
        out.append(dict(source=str(path),sha256=sha(path),time_s=float(fr.time),added_volume_m3=aud['actual_added_volume_m3'],
                 dt=np.diff(times).tolist(),**met(g)))
    assert out[0]['time_s']==out[1]['time_s']
    stats={k:dict(delta=out[1][k]-out[0][k],relative_abs=abs(out[1][k]/out[0][k]-1)) for k in ['L_m','H_m','W_mm','area_m2']}
    diff=geo[0].symmetric_difference(geo[1]).area
    data=dict(primary=out[0],comparison=out[1],comparison_audit=str(other),comparison_audit_hash=sha(other),differences=stats,symmetric_difference_m2=diff,intersection_over_union=geo[0].intersection(geo[1]).area/geo[0].union(geo[1]).area)
    print(stats,data['intersection_over_union'])
    write(W/'work/compare1977.json',data)
if __name__=='__main__':compare()

