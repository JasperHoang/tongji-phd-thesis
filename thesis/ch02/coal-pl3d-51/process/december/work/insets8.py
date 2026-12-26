"""Render and verify eight full-resolution PL3D footprints, preserving point-for-point front data."""
from front51 import *
from movie_en import plt,PathPatch,front_path,distance_transform_edt
from scipy.spatial import cKDTree
from shapely.geometry import box,Polygon
from shapely.ops import unary_union
from matplotlib import patheffects as pe
import itertools

LAYOUT=[
    (1977,115,176,149),
    (1989,174,197,149),
    (1998,259,181,149),
    (2013,340,177,149),
    (2022,308,280,304),
    (2025,404,280,304),
    (2049,485,266,304),
    (2073,556,268,304),
]
def insets(fig,top,rect,rr,limit,verts,target):
    assert len(rr)==51 and all(x['native_endpoint'] for x in rr)
    assert limit==12
    target.mkdir(exist_ok=True)
    scale=.96
    features={};labels=[];audits=[]
    for d,cx,cy,baseline in LAYOUT:
        r=find(rr,d);field=P(r['field'])
        assert sha(field)==r['field_sha256'] and sha(P(r['raw_state']))==r['raw_sha256']
        g=base.load_state(field);f=g['front_segments_m'];points=f.reshape(-1,2)
        xc,yc=(points.max(0)+points.min(0))/2
        nx,ny=int(g['nx']),int(g['ny']);xx=g['x_m'].reshape(ny,nx)[0];zz=g['depth_m'].reshape(ny,nx)[:,0]
        wet=g['active'].reshape(ny,nx).astype(bool);w=g['aperture_m'].reshape(ny,nx)*1000.
        assert abs(w.max()-r['W_mm'])<1.e-9 and 0<w.max()<=limit
        hx,hy=float(g['hx_m']),float(g['hy_m'])
        imw=w[tuple(distance_transform_edt(~wet,sampling=(hy,hx),return_distances=False,return_indices=True))]
        assert np.array_equal(imw[wet],w[wet])
        ww,hh=np.ptp(points,axis=0)+3.
        ax=fig.add_axes(rect(cx-ww*scale/2,cy-hh*scale/2,ww*scale,hh*scale))
        ax.axis('off');ax.patch.set_alpha(0)
        ax.set_xlim(xc-ww/2,xc+ww/2);ax.set_ylim(yc+hh/2,yc-hh/2)
        im=ax.imshow(imw[np.argsort(zz)],origin='lower',extent=(xx.min()-hx/2,xx.max()+hx/2,zz.min()-hy/2,zz.max()+hy/2),
               vmin=0,vmax=limit,cmap='jet',interpolation='bilinear',interpolation_stage='data',aspect='equal')
        path=front_path(f);path.should_simplify=False;ids=np.where(path.codes!=1)[0]
        seg=np.column_stack([path.vertices[ids-1],path.vertices[ids]])
        dif=np.minimum(cKDTree(f).query(seg)[0],cKDTree(f).query(seg[:,[2,3,0,1]])[0])
        assert len(f)==len(ids) and max(dif)==0
        im.set_clip_path(PathPatch(path,transform=ax.transData))
        ax.add_patch(PathPatch(path,fill=False,edgecolor='#132456',linewidth=.75,joinstyle='round',capstyle='round',antialiased=True))
        label=fig.text(cx/608,baseline/322,str(d)+' m',color='#102e48',ha='center',va='center',fontweight='bold',fontsize=13)
        label.set_path_effects([pe.Stroke(linewidth=1.6,foreground='#fcfbf8'),pe.Normal()])
        labels.append((d,label))
        features[str(d)]=unary_union([Polygon((ring-[xc,yc])*[scale,-scale]+[cx,cy]) for ring in rings(f)]).buffer(.4)
        audits.append(dict(depth_m=d,endpoint_error_m=float(max(dif)),segments=len(f),peak_width_mm=r['W_mm'],field_sha256=sha(field),center_pt=[cx,cy]))
    fig.canvas.draw()
    ren=fig.canvas.get_renderer()
    for d,txt in labels:
        bb=txt.get_window_extent(ren)
        features['label'+str(d)]=box(*(np.array(bb.extents)*72/fig.dpi)).buffer(.8)
    coords=top.transData.transform(np.asarray(verts).reshape(-1,2)).reshape(-1,4,2)*72/fig.dpi
    profiles=unary_union([Polygon(v).buffer(.23) for v in coords])
    plot=box(70,136,593,317)
    distances={(i,j):g.distance(h) for (i,g),(j,h) in itertools.combinations(features.items(),2)}
    distances.update({(i,'profiles'):g.distance(profiles) for i,g in features.items()})
    distances.update({(i,'frame'):g.distance(plot.boundary) if plot.contains(g) else 0. for i,g in features.items()})
    print('Minimum gaps in points',sorted(distances.items(),key=lambda q:q[1])[:6],flush=True)
    gaps=[dict(first=i,second=j,distance_pt=float(v)) for (i,j),v in distances.items()]
    write(target/'checks.json',dict(insets=audits,scale_pt_per_m=scale,width_scale_mm=[0,limit],gaps=gaps,clear=min(distances.values())>=1.5))

