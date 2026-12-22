from pathlib import Path
import numpy as np,json
R=Path(__file__).resolve().parent;P=R.parent/'projected_recovery_20260915/node_data';report=[]
for p in sorted(P.glob('*.npz')):
    z=np.load(p);bins=[np.arange(-60,61,10),np.arange(-80,81,10)];total=[np.zeros(12),np.zeros(16)];maxmean=0
    for typ in ('matrix','fracture'):
        xyz=z[typ+'_xyz'];xy=xyz[:,:2]-150;hist=z[typ+'_history_MPa'][:,0];rec=z[typ+'_recovery_MPa'][0];keep=(abs(xy[:,0])<=60)&(abs(xy[:,1])<=80)&(xyz[:,2]>=-40)&(xyz[:,2]<=-20);sel=z[typ+'_eligible'][0].astype(bool)&keep&(rec>.01)&((hist[0]-hist.min(0))>.01)
        for k,edge in enumerate(bins):
            n=np.histogram(xy[sel,k],edge)[0];v=np.histogram(xy[sel,k],edge,weights=rec[sel])[0];mean=np.divide(v,n,out=np.zeros_like(v),where=n>0);maxmean=max(maxmean,mean.max());total[k]+=n
    report.append({'case':p.stem,'max_count':int(max(x.max() for x in total)),'max_mean_MPa':float(maxmean)})
print('MAX_COUNT',max(x['max_count'] for x in report),'MAX_MEAN',max(x['max_mean_MPa'] for x in report))
assert max(x['max_count'] for x in report)<=1500 and max(x['max_mean_MPa'] for x in report)<=.5
(R/'qa/projection_scale_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
