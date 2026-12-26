"""Cross-depth PL3D GIF. Every frame is an independent saved field."""
from data import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,PathPatch
from matplotlib.collections import LineCollection
from matplotlib.font_manager import FontProperties
from matplotlib.colors import to_rgb
from matplotlib.ticker import MultipleLocator
from fracture_geometry import front_path
from build_depth_animation import LITH_COLORS
from PIL import Image
from io import BytesIO
ink='#1b374c'; navy='#172640'
zh='C:/Windows/Fonts/msyh.ttc'
zhbold='C:/Windows/Fonts/msyhbd.ttc'
def font(sz,bold=False):return FontProperties(fname=zhbold if bold else zh,size=sz)
def canvas():
    plt.rcParams.update({'font.family':'Arial','font.size':13,'axes.unicode_minus':False,'hatch.linewidth':.38,'axes.edgecolor':'#777e7a','xtick.color':ink,'ytick.color':ink})
    fig=plt.figure(figsize=(np.nextafter(9.12,10.),12),dpi=100)
    ax=fig.add_axes([100/912,125/1200,700/912,1000/1200])
    tr=fig.add_axes([800/912,125/1200,55/912,1000/1200])
    ax.set_xlim(-70,70); ax.set_ylim(2120,1920);ax.set_aspect('equal')
    tr.set_xlim(0,1);tr.set_ylim(2120,1920);tr.set_yticks([]);tr.set_xticks([])
    ax.set_yticks(np.arange(1920,2121,10))
    ax.tick_params(axis='y',length=4,width=.75,pad=7,labelsize=13)
    ax.yaxis.set_minor_locator(MultipleLocator(5))
    ax.set_xticks([]); ax.set_ylabel('模型深度 (m)',fontproperties=font(14),color=ink,labelpad=5)
    for t in (tr,ax):
        t.set_facecolor('#faf9f6')
        for sp in t.spines.values():sp.set_linewidth(.8);sp.set_zorder(20)
    bg=read(F/'snapshot/atlas_values.json')['layers']
    for layer in bg:
        top=layer['z_top_m'];bottom=layer['z_bottom_m']; lith=layer['lithology']
        # Use the same lithology and layer stress as the stratigraphic column in panel a.
        tone=(np.clip((layer['shmin_MPa']-31)/13,0,1))
        col=(1-tone)*np.array(to_rgb('#f6efe0'))+tone*np.array(to_rgb('#d7cab1'))
        if lith=='coal':col=np.array(to_rgb('#d3cec3'))
        if lith=='limestone':col=np.array(to_rgb('#dce4de'))
        ax.axhspan(top,bottom,facecolor=col,edgecolor='#afa591',linewidth=.4,zorder=1)
        hatch='....' if 'sand' in lith else '---' if 'mud' in lith else '' if lith=='coal' else '//'
        if bottom-top>=2:
            ax.add_patch(Rectangle((-70,top),140,bottom-top,facecolor='none',edgecolor='#b5a992',linewidth=0,alpha=.5,hatch=hatch,zorder=1.5))
        tr.add_patch(Rectangle((0,top),1,bottom-top,facecolor=LITH_COLORS.get(lith,'#ddd'),edgecolor='#857d6f',linewidth=.4,hatch=hatch))
        if layer['is_target_coal']:
            tr.add_patch(Rectangle((.82,top),.18,bottom-top,facecolor='#ad4e34',edgecolor='none',zorder=4))
    for start,end in [(1920,1950),(2100,2120)]:
        for t in (tr,ax):t.axhspan(start,end,facecolor='#f5f5f2',edgecolor='#d2d4d1',hatch='///',linewidth=.3,zorder=1)
    ax.grid(axis='y',linestyle='-',color='#8c8c80',alpha=.2,lw=.5,zorder=2)
    cax=fig.add_axes([100/912,78/1200,700/912,18/1200])
    cax.imshow(np.linspace(0,8,512).reshape(1,-1),aspect='auto',cmap='jet',extent=(0,8,0,1),origin='lower')
    cax.set_yticks([]);cax.set_xticks(np.arange(9));cax.tick_params(length=4,pad=4)
    for sp in cax.spines.values():sp.set_linewidth(.55)
    cax.set_xlabel('裂缝开度 (mm)',fontproperties=font(14),color=ink,labelpad=7)
    title=fig.text(100/912,.971,'',fontproperties=font(18,True),color=ink,va='center')
    qty=fig.text(855/912,.971,'',fontproperties=font(13),ha='right',color=ink,va='center')
    method=fig.text(100/912,.950,'',fontproperties=font(11.5),va='center')
    num=fig.text(855/912,.950,'',fontsize=12,color='#537082',ha='right',va='center')
    fig.canvas.draw()
    dx=abs(ax.transData.transform((1,0))[0]-ax.transData.transform((0,0))[0])
    dy=abs(ax.transData.transform((0,1))[1]-ax.transData.transform((0,0))[1])
    assert abs(dx-dy)<1.e-12
    return fig,ax,(title,qty,method,num)
def render(fig,ax,labels,row,i,count,timeline=False):
    d=row['depth_m'];time=row['elapsed_s'];vol=row['added_volume_m3']
    title,qty,method,num=labels
    title.set_text(f'射孔深度  {d} m')
    qty.set_text(f'新增注液 {vol:.3f} m³     注液时间 {time:.2f} s')
    tag=row['category']
    status={'archived':'原程序终态','native':'原程序续算终态','supplement':'固定网格前缘补算','partial':'原程序续算中间态','retained':'保留停算帧','time':'原程序时序'}[tag]
    method.set_text(status+(f"     缝长 {row['L_m']:.1f} m     缝高 {row['H_m']:.1f} m"))
    method.set_color({'supplement':'#99521b','partial':'#644686','retained':'#644686'}.get(tag,'#3d6472'))
    num.set_text(f'{i+1:02d} / {count:02d}')
    f=P(row['field']);assert sha(f)==row['field_sha256']
    state=base.load_state(f); fr=state['front_segments_m']; assert np.isfinite(fr).all()
    assert np.max(abs(fr[:,[0,2]]))<70 and np.min(fr[:,[1,3]])>1920 and np.max(fr[:,[1,3]])<2120
    nx,ny=int(state['nx']),int(state['ny'])
    xx=state['x_m'].reshape(ny,nx)[0]
    zz=state['depth_m'].reshape(ny,nx)[:,0]
    w=state['aperture_m'].reshape(ny,nx)*1000.
    assert w.max()<=8 and abs(w.max()-row['W_mm'])<1e-8
    active=state['active'].reshape(ny,nx).astype(bool)
    x0,x1=xx[0]-float(state['hx_m'])/2,xx[-1]+float(state['hx_m'])/2
    order=np.argsort(zz)
    y0,y1=zz.min()-float(state['hy_m'])/2,zz.max()+float(state['hy_m'])/2
    # Nearest-neighbour cell color, clipped by the stored front; no frame interpolation.
    mesh=ax.imshow(np.ma.masked_where(~active[order],w[order]),origin='lower',extent=(x0,x1,y0,y1),zorder=5,
                 vmin=0,vmax=8,cmap='jet',interpolation='nearest',aspect='equal')
    path=front_path(fr)
    assert len(fr)==sum(path.codes!=1)
    mesh.set_clip_path(PathPatch(path,transform=ax.transData))
    edge=PathPatch(path,fill=False,ec='#162252',linewidth=1.05,joinstyle='round',zorder=6)
    ax.add_patch(edge)
    pt=ax.scatter([float(state.get('source_actual_x_m',0.))],[d],s=30,marker='o',fc='#101826',ec='white',lw=1.1,zorder=8)
    fig.canvas.draw();rend=fig.canvas.get_renderer()
    assert title.get_window_extent(rend).x1+6<qty.get_window_extent(rend).x0
    assert method.get_window_extent(rend).x1+6<num.get_window_extent(rend).x0
    rgb=Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy())
    for art in [mesh,edge,pt]:art.remove()
    return rgb
def make(variant,timeline=False):
    out=W/'work'/variant;rows=read(out/'source.json')
    assert len(rows)==45 and [s['depth_m'] for s in rows]==sorted(s['depth_m'] for s in rows)
    fig,ax,lab=canvas()
    frames=[];dur=[];manifest=[]
    for i,r in enumerate(rows):
        im=render(fig,ax,lab,r,i,len(rows),timeline)
        if i==0:
            # Single palette retains layer colors, typography and normalized width colors throughout.
            earth=np.array(im.quantize(colors=112,method=Image.Quantize.MEDIANCUT).getpalette()[:336]).reshape(-1,3)
            ramp=(plt.get_cmap('jet')(np.linspace(0.,1.,136))[:,:3]*255).round().astype(np.uint8)
            fixed=np.array([to_rgb(x) for x in ['#99521b','#644686','#162252','#101826','#ffffff','#1b374c','#3d6472','#ad4e34']])*255
            palette=Image.new('P',(1,1));palette.putpalette(np.vstack([earth,ramp,fixed]).astype(np.uint8).ravel().tolist())
        frame=im.quantize(palette=palette,dither=Image.Dither.NONE)
        delay=850 if r['depth_m'] in (1950,1971,1992,1998,2016,2022,2049,2082,2100) else 550
        frames.append(frame);dur.append(delay)
        manifest.append(dict(frame=i+1,delay_ms=delay,**r))
    plt.close(fig)
    target=out/'depth.gif'
    frames[0].save(target,save_all=True,append_images=frames[1:],duration=dur,loop=0,disposal=1,optimize=False)
    with Image.open(target) as gif:
        assert gif.n_frames==len(rows) and gif.info['loop']==0 and gif.size==(912,1200)
        decoded=[]
        for i,r in enumerate(rows):
            gif.seek(i);snap=gif.convert('RGB');assert gif.info['duration']==dur[i]
            raw=snap.tobytes();decoded.append(hashlib.sha256(raw).hexdigest())
            assert frames[i].convert('RGB').tobytes()==raw
            if r['depth_m'] in (1950,1998,2019,2022,2064,2100):snap.save(out/('frame_'+str(r['depth_m'])+'.png'))
        assert len(set(decoded))==len(rows)
    write(out/'animation.json',dict(frames=manifest,total_duration_ms=sum(dur),unique_frames=len(set(decoded)),shape=[912,1200],decoded_match=True,filename=target.name,sha256=sha(target)))
    print(target,target.stat().st_size,sum(dur))
if __name__=='__main__':make(sys.argv[1])

