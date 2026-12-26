"""A magnified English view of each saved PL3D front for the template's narrow profile column."""
from front51 import *
from movie_en import canvas,Image,plt,PathPatch,front_path,polygon_area,distance_transform_edt,cKDTree,to_rgb
from matplotlib.ticker import FixedLocator
from matplotlib.text import Text
def export(proof):
    out=W/'work'/('english51test' if proof else 'english51')
    s=read(out/'settings.json');limit=s['width_limit_mm'];rr=read(out/'source.json')
    audit=read(out/'animation.json');assert len(rr)==51==len(audit['frames'])
    fig,ax,labels=canvas()
    for a in labels:a.remove()
    for a in fig.axes[1:]:a.remove()
    fig.set_size_inches(9.2000001,13.2000001);fig.set_dpi(100)
    def box(x,y,w,h):return [x/920,y/1320,w/920,h/1320]
    ax.set_position(box(163,249,727,861))
    ax.set_xlim(-60,60);ax.set_ylabel('');ax.yaxis.set_minor_locator(FixedLocator([]))
    ax.tick_params(axis='y',length=7,width=2,pad=6,labelsize=34)
    def txt(x,y,size,align='center'):
        return fig.text(x/920,y/1320,'',fontsize=size,fontweight='bold',va='center',ha=align,color='#17364c')
    head=txt(460,1253,48);sub=txt(460,1166,35)
    cax=fig.add_axes(box(80,142,760,37))
    cax.imshow(np.linspace(0,limit,512).reshape(1,-1),aspect='auto',cmap='jet',extent=(0,limit,0,1),origin='lower')
    cax.set_yticks([]);cax.set_xticks(np.linspace(0,limit,5));cax.tick_params(length=6,pad=2,labelsize=33)
    cax.set_xlabel('Fracture width (mm)',fontsize=34,color='#17364c',labelpad=2)
    frames=[];checks=[];dur=[]
    for i,r in enumerate(rr):
        d=r['depth_m'];s=base.load_state(P(r['field']));fr=s['front_segments_m'];g=audit['frames'][i]
        assert g['field_sha256']==r['field_sha256']==sha(P(r['field']))
        head.set_text(f'Perforation at {d} m')
        sub.set_text(f"{r['added_volume_m3']:.3f} m³ injected" if r['native_endpoint'] else f"{r['added_volume_m3']:.3f} m³ at shutdown")
        half=60*861/727
        low=int(np.floor((d-half+6)/25)+1)*25
        ax.set_yticks(np.arange(low,d+half-6,25));ax.set_ylim(d+half,d-half)
        assert np.max(np.abs(fr[:,[0,2]]))<60 and np.max(np.abs(fr[:,[1,3]]-d))<half
        nx,ny=int(s['nx']),int(s['ny']);xx=s['x_m'].reshape(ny,nx)[0];z=s['depth_m'].reshape(ny,nx)[:,0]
        wet=s['active'].reshape(ny,nx).astype(bool);w=s['aperture_m'].reshape(ny,nx)*1000.
        assert w.max()<=limit and abs(w.max()-r['W_mm'])<1e-8
        hx,hy=float(s['hx_m']),float(s['hy_m'])
        idx=distance_transform_edt(~wet,sampling=(hy,hx),return_distances=False,return_indices=True)
        wc=w[tuple(idx)];assert np.array_equal(wc[wet],w[wet])
        ext=(xx[0]-hx/2,xx[-1]+hx/2,z.min()-hy/2,z.max()+hy/2)
        mesh=ax.imshow(wc[np.argsort(z)],origin='lower',extent=ext,zorder=5,vmin=0,vmax=limit,cmap='jet',interpolation='bilinear',interpolation_stage='data',aspect='equal')
        path=front_path(fr);path.should_simplify=False;ids=np.where(path.codes!=1)[0]
        seg=np.column_stack([path.vertices[ids-1],path.vertices[ids]])
        diff=np.minimum(cKDTree(fr).query(seg)[0],cKDTree(fr).query(seg[:,[2,3,0,1]])[0])
        assert len(fr)==len(ids) and max(diff)==0
        mesh.set_clip_path(PathPatch(path,transform=ax.transData))
        edge=PathPatch(path,fill=False,ec='#132456',linewidth=2,joinstyle='round',capstyle='round',antialiased=True,zorder=6);ax.add_patch(edge)
        pt=ax.scatter([float(s.get('source_actual_x_m',0.))],[d],s=160,fc='#101826',ec='white',lw=2,zorder=8)
        fig.canvas.draw();rend=fig.canvas.get_renderer()
        for text in [head,sub,*ax.get_yticklabels(),cax.xaxis.label,*cax.get_xticklabels()]:
            b=text.get_window_extent(rend)
            assert min(b.x0,b.y0,fig.bbox.width-b.x1,fig.bbox.height-b.y1)>0,(text,b)
        im=Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy());assert im.size==(920,1320)
        if i==0:
            pal=Image.open(out/'depth_en.gif');palette=Image.new('P',(1,1));palette.putpalette(pal.getpalette());pal.close()
        q=im.quantize(palette=palette,dither=Image.Dither.NONE);frames.append(q);dur.append(g['delay_ms'])
        checks.append(dict(depth_m=d,segments=len(ids),endpoint_error_m=float(max(diff)),sha256=hashlib.sha256(q.convert('RGB').tobytes()).hexdigest()))
        for a in (mesh,edge,pt):a.remove()
    plt.close(fig);target=out/'profile.gif'
    frames[0].save(target,save_all=True,append_images=frames[1:],duration=dur,loop=0,disposal=1,optimize=False)
    with Image.open(target) as gif:
        assert gif.n_frames==51 and gif.info['loop']==0
        for i,q in enumerate(checks):
            gif.seek(i);assert gif.info['duration']==dur[i] and hashlib.sha256(gif.convert('RGB').tobytes()).hexdigest()==q['sha256']
    write(out/'profile_checks.json',dict(frames=checks,gif_sha256=sha(target)))
    print(target,target.stat().st_size)
if __name__=='__main__':export('--test' in sys.argv)


