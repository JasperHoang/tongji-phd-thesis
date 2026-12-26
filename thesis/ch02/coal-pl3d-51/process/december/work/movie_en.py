"""English slide 11 animation with preserved native, oriented Ffront coordinates."""
from data import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,PathPatch
from matplotlib.ticker import MultipleLocator
from matplotlib.colors import to_rgb
from matplotlib.text import Text
from fracture_geometry import front_path, polygon_area, front_components
from build_depth_animation import LITH_COLORS
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
import re
ink='#17364c'
width,height=1116,1560
def label(fig,x,y,sz,align='left',bold=False,color=ink):
    return fig.text(x/width,1-y/height,'',fontsize=sz,fontweight='bold' if bold else 'normal',
              color=color,va='center',ha=align)
def canvas():
    plt.rcParams.update({'font.family':'Arial','font.size':21,'axes.unicode_minus':False,'hatch.linewidth':.44,
         'axes.edgecolor':'#80837f','xtick.color':ink,'ytick.color':ink,'path.simplify':False,'agg.path.chunksize':0})
    fig=plt.figure(figsize=(np.nextafter(width/100.,12.),np.nextafter(height/100.,16.)),dpi=200)
    def axes(x,y,w,h):return fig.add_axes([x/width,y/height,w/width,h/height])
    left=154
    ax=axes(left,190,840,1200); tr=axes(left+840,190,76,1200)
    ax.set_xlim(-70,70);ax.set_ylim(2120,1920);ax.set_aspect('equal')
    tr.set_xlim(0,1);tr.set_ylim(2120,1920);tr.set_yticks([]);tr.set_xticks([])
    ax.set_yticks(np.arange(1920,2121,20))
    ax.tick_params(axis='y',length=6,width=1.0,pad=8,labelsize=22)
    ax.yaxis.set_minor_locator(MultipleLocator(10))
    ax.set_xticks([]);ax.set_ylabel('Model depth (m)',fontsize=24,color=ink,labelpad=9)
    for t in (tr,ax):
        t.set_facecolor('#faf9f6')
        for sp in t.spines.values():sp.set_linewidth(.9);sp.set_zorder(20)
    for layer in read(F/'snapshot/atlas_values.json')['layers']:
        top,bottom,lith=(layer[k] for k in ['z_top_m','z_bottom_m','lithology'])
        tone=np.clip((layer['shmin_MPa']-31)/13,0,1)
        col=(1-tone)*np.array(to_rgb('#f6efe0'))+tone*np.array(to_rgb('#d7cab1'))
        if lith=='coal':col=np.array(to_rgb('#d3cec3'))
        if lith=='limestone':col=np.array(to_rgb('#dce4de'))
        ax.axhspan(top,bottom,facecolor=col,edgecolor='#afa591',linewidth=.42,zorder=1)
        hatch='....' if 'sand' in lith else '---' if 'mud' in lith else '' if lith=='coal' else '//'
        if bottom-top>=2:ax.add_patch(Rectangle((-70,top),140,bottom-top,facecolor='none',edgecolor='#b5a992',linewidth=0,alpha=.5,hatch=hatch,zorder=1.5))
        tr.add_patch(Rectangle((0,top),1,bottom-top,facecolor=LITH_COLORS.get(lith,'#ddd'),edgecolor='#857d6f',linewidth=.4,hatch=hatch))
        if layer['is_target_coal']:tr.add_patch(Rectangle((.77,top),.23,bottom-top,facecolor='#ac472b',edgecolor='none',zorder=4))
    for start,end in [(1920,1950),(2100,2120)]:
        for t in (tr,ax):t.axhspan(start,end,facecolor='#f5f5f2',edgecolor='#d2d4d1',hatch='///',linewidth=.35,zorder=1)
    ax.grid(axis='y',linestyle='-',color='#8c8c80',alpha=.23,lw=.6,zorder=2)
    cax=axes(left,85,840,28)
    cax.imshow(np.linspace(0,8,512).reshape(1,-1),aspect='auto',cmap='jet',extent=(0,8,0,1),origin='lower')
    cax.set_yticks([]);cax.set_xticks(np.arange(9));cax.tick_params(length=5,pad=3,labelsize=21)
    for sp in cax.spines.values():sp.set_linewidth(.65)
    cax.set_xlabel('Fracture width (mm)',fontsize=23,color=ink,labelpad=4)
    labels=[label(fig,50,42,30,bold=True),label(fig,1070,42,22,'right',True,'#456579'),
            label(fig,50,96,22),label(fig,1070,96,22,'right'),
            label(fig,50,137,21, color='#246a66'),label(fig,1070,137,21,'right'),
            label(fig,154,1409,22,bold=True),label(fig,994,1409,22,'right',True)]
    fig.canvas.draw()
    dx,dy=np.abs(ax.transData.transform((1,1))-ax.transData.transform((0,0)))
    assert abs(dx-dy)<1e-11
    return fig,ax,labels
def render(fig,ax,lab,r,i):
    d=r['depth_m'];tag=r['category'];assert tag in ['archived','native','partial','retained']
    status={'archived':'PL3D final state','native':'PL3D final state','partial':'PL3D intermediate state','retained':'PL3D retained state'}[tag]
    lab[4].set_color('#72498a' if tag=='partial' else '#76491d' if tag=='retained' else '#21645e')
    for t,v in zip(lab,[f'Perforation depth   {d} m',f'{i+1:02d} / 45',f"Injected volume   {r['added_volume_m3']:.3f} m³",
                    f"Pumping time   {r['elapsed_s']:.2f} s",status,f"Peak width   {r['W_mm']:.2f} mm",
                    f"Length   {r['L_m']:.1f} m",f"Height   {r['H_m']:.1f} m"]):t.set_text(v)
    f=P(r['field']);assert sha(f)==r['field_sha256']
    s=base.load_state(f);fr=s['front_segments_m']
    assert np.isfinite(fr).all() and np.max(abs(fr[:,[0,2]]))<70 and np.min(fr[:,[1,3]])>1920 and np.max(fr[:,[1,3]])<2120
    area=polygon_area(fr);assert abs(area-r['area_m2'])<1e-6
    nx,ny=int(s['nx']),int(s['ny'])
    xx=s['x_m'].reshape(ny,nx)[0]
    zz=s['depth_m'].reshape(ny,nx)[:,0]
    w=s['aperture_m'].reshape(ny,nx)*1000.
    assert w.max()<=8 and abs(w.max()-r['W_mm'])<1e-8
    active=s['active'].reshape(ny,nx).astype(bool)
    # Extend only the boundary color for the display interpolation stencil.
    # The exact saved front clips off the extension, so no grid mask outlines appear.
    idx=distance_transform_edt(~active,sampling=(float(s['hy_m']),float(s['hx_m'])),return_distances=False,return_indices=True)
    wc=w[tuple(idx)];assert np.array_equal(wc[active],w[active])
    x0,x1=xx[0]-float(s['hx_m'])/2,xx[-1]+float(s['hx_m'])/2
    y0,y1=zz.min()-float(s['hy_m'])/2,zz.max()+float(s['hy_m'])/2
    mesh=ax.imshow(wc[np.argsort(zz)],origin='lower',extent=(x0,x1,y0,y1),zorder=5,
                 vmin=0,vmax=8,cmap='jet',interpolation='bilinear',interpolation_stage='data',aspect='equal')
    path=front_path(fr);path.should_simplify=False
    ids=np.where(path.codes!=1)[0]
    seg=np.column_stack([path.vertices[ids-1],path.vertices[ids]])
    diff=np.minimum(cKDTree(fr).query(seg)[0],cKDTree(fr).query(seg[:,[2,3,0,1]])[0])
    assert len(fr)==len(ids) and max(diff)<1e-7
    mesh.set_clip_path(PathPatch(path,transform=ax.transData))
    edge=PathPatch(path,fill=False,ec='#132456',linewidth=1.12,joinstyle='round',capstyle='round',antialiased=True,zorder=6)
    ax.add_patch(edge)
    pt=ax.scatter([float(s.get('source_actual_x_m',0.))],[d],s=50,fc='#101826',ec='white',lw=1.3,zorder=8)
    fig.canvas.draw();rend=fig.canvas.get_renderer()
    for a,b in zip(lab[::2],lab[1::2]):assert a.get_window_extent(rend).x1+30<b.get_window_extent(rend).x0
    boxes=[t.get_window_extent(rend) for t in lab+[ax.yaxis.label,*ax.get_yticklabels(),fig.axes[2].xaxis.label,*fig.axes[2].get_xticklabels()]]
    assert min(min(t.x0,t.y0,fig.bbox.width-t.x1,fig.bbox.height-t.y1) for t in boxes)>0
    assert not any(re.search(r'[\u3400-\u9fff]',t.get_text()) for t in fig.findobj(Text))
    rgb=Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy()).resize((width,height),Image.Resampling.LANCZOS)
    for art in [mesh,edge,pt]:art.remove()
    return rgb,dict(front_segments=len(fr),max_endpoint_error_m=float(max(diff)),area_error_m2=float(abs(area-r['area_m2'])),components=int(sum(path.codes==1)))
def make(variant,test=False):
    out=W/'work'/variant;rows=read(out/'source.json')
    assert len(rows)==45 and [s['depth_m'] for s in rows]==sorted(s['depth_m'] for s in rows)
    fig,ax,lab=canvas()
    frames=[];dur=[];manifest=[]
    for i,r in enumerate(rows):
        if test and r['depth_m'] not in (2019,2022,2070):continue
        im,audit=render(fig,ax,lab,r,i)
        if test:im.save(out/f"test{r['depth_m']}.png");continue
        if i==0:
            earth=np.array(im.quantize(colors=102,method=Image.Quantize.MEDIANCUT).getpalette()[:306]).reshape(-1,3)
            ramp=(plt.get_cmap('jet')(np.linspace(0.,1.,144))[:,:3]*255).round().astype(np.uint8)
            fixed=np.array([to_rgb(x) for x in ['#76491d','#72498a','#132456','#101826','#ffffff','#17364c','#21645e','#ac472b','#456579','#80837f']])*255
            palette=Image.new('P',(1,1));palette.putpalette(np.vstack([earth,ramp,fixed]).astype(np.uint8).ravel().tolist())
        frame=im.quantize(palette=palette,dither=Image.Dither.NONE)
        delay=1350 if r['depth_m'] in (1950,1971,1992,1998,2016,2022,2049,2082,2100) else 950
        frames.append(frame);dur.append(delay)
        manifest.append(dict(frame=i+1,delay_ms=delay,front_check=audit,**r))
    plt.close(fig)
    if test:return
    target=out/'depth_en.gif'
    frames[0].save(target,save_all=True,append_images=frames[1:],duration=dur,loop=0,disposal=1,optimize=False)
    with Image.open(target) as gif:
        assert gif.n_frames==len(rows) and gif.info['loop']==0 and gif.size==(width,height)
        decoded=[]
        for i,r in enumerate(rows):
            gif.seek(i);snap=gif.convert('RGB');assert gif.info['duration']==dur[i]
            raw=snap.tobytes();decoded.append(hashlib.sha256(raw).hexdigest())
            assert frames[i].convert('RGB').tobytes()==raw
            if r['depth_m'] in (1950,1998,2019,2022,2034,2040,2043,2061,2064,2070,2100):snap.save(out/('frame_'+str(r['depth_m'])+'.png'))
        assert len(set(decoded))==len(rows)
    write(out/'animation.json',dict(frames=manifest,total_duration_ms=sum(dur),unique_frames=len(set(decoded)),shape=[width,height],decoded_match=True,filename=target.name,sha256=sha(target)))
    print(target,target.stat().st_size,sum(dur))
if __name__=='__main__':make(sys.argv[1],len(sys.argv)>2)

