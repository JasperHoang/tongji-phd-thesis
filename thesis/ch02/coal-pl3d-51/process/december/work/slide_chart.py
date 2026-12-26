"""Projection view of slide 11. Read the same audited width rows and the same PL3D endpoints."""
from front51 import *
from movie_en import plt,PathPatch,front_path,distance_transform_edt,to_rgb
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
from matplotlib.ticker import MultipleLocator
from PIL import Image
def export(proof):
    out=W/'work'/('english51test' if proof else 'english51')
    expanded='--eight' in sys.argv
    if expanded:assert not proof
    dpi=432 if expanded else 288
    limit=read(out/'settings.json')['width_limit_mm'];rr=read(out/'source.json')
    meta=read(out/'atlas/render_metadata_width_en.json')
    assert meta['width_limits_mm']==[0,limit] and meta['plotted_width_vs_raw_row_max_error_mm']<1e-8
    rows=list(csv.DictReader((out/'atlas/data/width_violin_rows_en.csv').open(encoding='utf-8-sig')))
    fgcol='#16334b'
    plt.rcParams.update({'font.family':'Arial','font.size':12.5,'axes.unicode_minus':False,'path.simplify':False,
       'axes.edgecolor':'#778995','xtick.color':fgcol,'ytick.color':fgcol,'axes.labelcolor':fgcol,'axes.linewidth':.8})
    width,height=608,322
    fig=plt.figure(figsize=(width/72+1e-7,height/72+1e-7),dpi=dpi)
    def rect(x,y,w,h):return [x/width,y/height,w/width,h/height]
    top=fig.add_axes(rect(70,136,523,181));bottom=fig.add_axes(rect(70,40,523,65),sharex=top)
    top.set_ylim(2120,1920);top.set_xlim(1946,2104);top.set_yticks([1950,2000,2050,2100])
    top.tick_params(labelbottom=False,bottom=False);top.set_ylabel('Depth (m)',fontsize=13,labelpad=3)
    assert max(max(r["L_m"],r["H_m"]) for r in rr)<118
    bottom.set_ylim(0,120);bottom.set_yticks([0,50,100]);bottom.set_xticks(np.arange(1950,2101,25))
    bottom.set_ylabel('Span (m)',fontsize=13,labelpad=3);bottom.set_xlabel('Perforation depth (m)',fontsize=13,labelpad=1.5)
    for a in [top,bottom]:
        a.tick_params(length=3,pad=3)
        a.set_axisbelow(True)
        a.grid(axis='y',color='#8997a3',alpha=.38,lw=.55,zorder=.5)
    top.set_facecolor('#f6f7f8')
    for t in read(F/'snapshot/atlas_values.json')['layers']:
        tone=np.clip((t['shmin_MPa']-31)/13,0,1)
        col=(1-tone)*np.array(to_rgb('#f9f3e6'))+tone*np.array(to_rgb('#d8ceb9'))
        if t['lithology']=='coal':col='#cec8b8'
        top.axhspan(t['z_top_m'],t['z_bottom_m'],fc=col,ec='#aea694',lw=.19,zorder=0)
        if t['is_target_coal']:top.axhspan(t['z_top_m'],t['z_bottom_m'],xmin=0,xmax=.009,fc='#aa4528',ec='none',zorder=1)
    verts=[];arr=[];n=0;scale=meta['horizontal_violin_scale_per_mm']
    top.plot([1950,2100],[1950,2100],lw=.9,ls='--',color='#3d586d',zorder=1)
    for item in rr:
        d=item['depth_m']
        data=sorted([x for x in rows if x['case_id']==item['case_id']],key=lambda r:float(r['row_depth_m']))
        z=np.array([float(x['row_depth_m']) for x in data])
        wt=np.array([float(x['max_aperture_mm']) for x in data]);assert abs(wt.max()-item['W_mm'])<1e-8
        n+=len(wt);xv=wt*scale/2
        for ix in np.split(np.arange(len(wt)),np.where(np.diff(z)>.501)[0]+1):
            if not len(ix):continue
            xx=np.r_[0,xv[ix],0];yy=np.r_[z[ix[0]]-.25,z[ix],z[ix[-1]]+.25]
            for j in range(1,len(yy)):
                verts.append([(d-xx[j-1],yy[j-1]),(d+xx[j-1],yy[j-1]),(d+xx[j],yy[j]),(d-xx[j],yy[j])])
                arr.append(float(wt[ix[min(j-1,len(ix)-1)]]))
            top.plot(np.r_[d-xx,d+xx[::-1]],np.r_[yy,yy[::-1]],c='#142e63',lw=.42,zorder=4)
    assert n==meta['plotted_depth_rows_checked']
    pc=PolyCollection(verts,array=np.array(arr),edgecolors='face',linewidths=.12,cmap='jet',norm=Normalize(0,limit),zorder=3)
    top.add_collection(pc)
    if expanded:
        from insets8 import insets
        out=out/'extra8'
        insets(fig,top,rect,rr,limit,verts,out)
    for d,cx,cy in ([] if expanded else [(2022,350,283),(2025,471,283)]):
        t=find(rr,d);g=base.load_state(P(t['field']));f=g['front_segments_m'];points=f.reshape(-1,2)
        xc,yc=(points.max(0)+points.min(0))/2
        nx,ny=int(g['nx']),int(g['ny']);xx=g['x_m'].reshape(ny,nx)[0];zz=g['depth_m'].reshape(ny,nx)[:,0]
        wet=g['active'].reshape(ny,nx).astype(bool);w=g['aperture_m'].reshape(ny,nx)*1000.
        hx,hy=float(g['hx_m']),float(g['hy_m']);imw=w[tuple(distance_transform_edt(~wet,sampling=(hy,hx),return_distances=False,return_indices=True))]
        zoom=fig.add_axes(rect(cx-58,cy-16,116,32));zoom.axis('off');zoom.patch.set_alpha(0)
        zoom.set_xlim(xc-58,xc+58);zoom.set_ylim(yc+16,yc-16)
        assert np.max(np.abs(points[:,0]-xc))<58 and np.max(np.abs(points[:,1]-yc))<16
        im=zoom.imshow(imw[np.argsort(zz)],origin='lower',extent=(xx.min()-hx/2,xx.max()+hx/2,zz.min()-hy/2,zz.max()+hy/2),
                  vmin=0,vmax=limit,cmap='jet',interpolation='bilinear',interpolation_stage='data',aspect='equal')
        path=front_path(f);path.should_simplify=False
        im.set_clip_path(PathPatch(path,transform=zoom.transData))
        zoom.add_patch(PathPatch(path,fill=False,edgecolor='#132456',linewidth=.75,joinstyle='round'))
        fig.text(cx/width,(cy+20)/height,str(d)+' m',color=fgcol,ha='center',va='center',fontweight='bold',fontsize=13)
    depths=[v['depth_m'] for v in rr]
    for key,col,mark,title in [('L_m','#165c9c','o','Length'),('H_m','#c34a32','s','Height')]:
        ys=[item[key] for item in rr];bottom.plot(depths,ys,color=col,marker=mark,ms=3.7,lw=1.55,label=title)
        if not rr[16]['native_endpoint']:bottom.plot([1998],[ys[16]],color=col,marker=mark,ms=5,mfc='white',mew=1.3,lw=0)
    bottom.legend(ncol=2,frameon=False,bbox_to_anchor=(1,1.37),loc='upper right',handlelength=2.2,handletextpad=.45,borderaxespad=0,prop={"size":13,"weight":"bold"},labelcolor=fgcol,columnspacing=1.3)
    cax=fig.add_axes(rect(154,119,124,8));cax.imshow(np.linspace(0,limit,256).reshape(1,-1),aspect='auto',cmap='jet',extent=(0,limit,0,1))
    cax.set_yticks([]);cax.set_xticks([])
    for sp in cax.spines.values():sp.set_linewidth(.45)
    for x,s,ha in [(70,'Width (mm)','left'),(150,'0','right'),(282,str(limit),'left')]:
        fig.text(x/width,123/height,s,fontsize=12.4,color=fgcol,va='center',ha=ha)
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    for t in [*top.get_yticklabels(),*bottom.get_yticklabels(),*bottom.get_xticklabels(),top.yaxis.label,bottom.yaxis.label,bottom.xaxis.label]:
        b=t.get_window_extent(renderer)
        assert min(b.x0,b.y0,fig.bbox.width-b.x1,fig.bbox.height-b.y1)>0,(t,b)
    fig.savefig(out/'projection.png',dpi=dpi);plt.close(fig)
    with Image.open(out/'projection.png') as im:im.resize((1216,644) if expanded else (912,483),Image.Resampling.LANCZOS).save(out/'projection_preview.png')
    print(n,'verified width rows',len(rr),'pairs of L, H')
if __name__=='__main__':export('--test' in sys.argv)


