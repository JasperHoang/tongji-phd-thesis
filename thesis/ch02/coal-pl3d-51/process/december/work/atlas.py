"""Rebuild only the page-11 figure using the original audited plotting code."""
from data import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from types import ModuleType
from scipy.spatial import cKDTree
from matplotlib.path import Path as MplPath
from matplotlib.collections import QuadMesh
from matplotlib.patches import PathPatch

def draw(variant):
    out=W/'work'/variant;rows=read(out/'source.json')
    values=read(F/'snapshot/atlas_values.json')
    selection=read(F/'snapshot/selection.json');doc=read(F/'snapshot/comparison.json')
    source_fronts={};metrics={};values['faces']={}
    selected={r['case_id'] for r in rows}
    values['availability']=[{'case_id':r['case_id'],'injection_depth_m':r['depth_m'],'eligible_target_state':r['case_id'] in selected} for r in doc['source_rows']]
    values['terminal_qualified_count']=sum(r['native_endpoint'] for r in rows)
    for k in ('metrics','rows','columns','identities'):values[k]=[]
    for r in rows:
        cid=r['case_id'];f=P(r['field']);assert sha(f)==r['field_sha256']
        grid=base.load_state(f); m,rr,cc,face=base.analyse_state({'case_id':cid},grid,f)
        assert abs(m['L_max_fill_mean_m']-r['L_m'])<1e-8 and abs(m['H_max_fill_mean_m']-r['H_m'])<1e-8
        assert abs(m['area_fill_front_difference_m2'])<1e-6
        m.update(added_volume_m3=r['added_volume_m3'],injection_duration_s=r['elapsed_s'],category=r['category'],remaining_m3=max(0.,3.6-r['added_volume_m3']))
        values['metrics'].append(m);metrics[cid]=m;values['rows'].extend(rr);values['columns'].extend(cc)
        values['identities'].append(dict(case_id=cid,path=str(f),sha256_before=sha(f),sha256_after=sha(f),unchanged=True,
                    original_source=r['raw_state'],original_source_sha256=r['raw_sha256']))
        values['faces'][cid]=face
        source_fronts[hashlib.sha256(np.asarray(face.front).tobytes()).hexdigest()]=cid
    base.write_csv(out/'metrics.csv',values['metrics'])
    # Use v22's original front verification and eight anchors without writing to the archive.
    build=(F/'.build/build_atlas.py').read_text('utf-8')
    namespace=dict(globals(),**locals())
    exec(build[build.index('inset_ids='):build.index("output=W/'figures/atlas'")],namespace)
    p=F/'figures/atlas_uniform.py';src=p.read_text('utf-8')
    a=src.index('    fig.text(.19,.043');b=src.index('    fig.canvas.draw()',a)
    src=src[:a]+'''
    # The extra symbols on the lower axis identify calculation method, not physical values.
    tags=[('supplement','D','#b45d16'),('partial','v','#69489a'),('retained','s','#343e48')]
    for tag,marker,clr in tags:
        xs=[r['depth_m'] for r in dataset if r['category']==tag]
        if not xs:continue
        ax_c.scatter(xs,np.full(len(xs),.048),transform=ax_c.get_xaxis_transform(),marker=marker,
                     s=21,edgecolors='white',linewidths=.5,facecolors=clr,zorder=8)
    n0=sum(x['native_endpoint'] for x in dataset)
    n1=sum(x['category']=='supplement' for x in dataset)
    n2=sum(x['category']=='partial' for x in dataset)
    lead=f"Native PL3D reached 3.6 m³ at {n0} of 45 depths."
    if n1:lead+=f" A fixed-grid front model completed {n1} additional cases."
    else:lead+=f" The other {45-n0} profiles show the latest accepted states."
    fig.text(.18,.043,lead,fontsize=8.9,color=INK)
    fig.text(.18,.023,r"$w(z)$ is the maximum cell-average opening at each depth. All insets use the same 1:1 scale.",fontsize=8.2,color="#495e6e")
    fig.text(.18,.005,"Injected volumes exclude the seed. Pump rates and durations vary by case.",fontsize=8.1,color="#495e6e")
    tx=.712
    tags_text={'supplement':f"Fixed-grid continuation to 3.6 m³ ({n1})",'partial':f"Native continuation below 3.6 m³ ({n2})",'retained':"1998 m retained at 3.526 m³"}
    j=0
    for tag,marker,clr in tags:
        if not any(r['category']==tag for r in dataset):continue
        y=.051-.020*j
        fig.add_artist(Line2D([tx],[y],transform=fig.transFigure,marker=marker,ms=4.8,ls="none",color=clr))
        fig.text(tx+.009,y,tags_text[tag],fontsize=8.5,color=INK,ha='left',va='center')
        j+=1
    # The same 0-8 mm normalization applies to every panel and GIF frame.
    cax=fig.add_axes([.777,.931,.176,.012])
    cax.imshow(np.linspace(0,width_limit,512).reshape(1,-1),aspect='auto',cmap='jet',extent=(0,width_limit,0,1),origin='lower')
    cax.set_yticks([]);cax.set_xticks(np.linspace(0,width_limit,5))
    cax.tick_params(length=2,labelsize=8,pad=2,colors=INK)
    cax.set_title("Fracture width (mm)",color=INK,fontsize=9.5,pad=4)
    for sp in cax.spines.values():sp.set_linewidth(.45);sp.set_color('#6e808d')
'''+src[b:]
    src=src.replace('for suffix in ("png","pdf","svg"):', 'for suffix in ("png",):').replace('for s in ("png","pdf","svg")','for s in ("png",)')
    src=src.replace('"all_aperture_colorbars_removed":True,"colorbar_axes_count":0','"all_aperture_colorbars_removed":False,"colorbar_axes_count":1')
    src=src.replace('"publication_success_count":count','"shown_count":count')
    if variant.startswith('english'):
        from enlarge import style
        src=style(src)
    atlas=ModuleType('p11_atlas');atlas.dataset=rows
    exec(compile(src,str(p),'exec'),atlas.__dict__)
    meta=atlas.build(out/'atlas',dpi=300,values=values,campaign={'cases':doc['source_rows']},width_limit_mm=8.)
    assert set(namespace['front_audits'])=={cid for cid,_ in namespace['inset_ids']}
    assert all(c['every_mesh_clipped_to_front'] for c in namespace['clip_audits'])
    assert len(meta['insets'])==8 and not meta['inset_collisions']
    write(out/'clip_checks.json',namespace['front_audits'])
    file=out/'atlas/Coal_Retained_MaxWidth_Violins_EN.png'
    from PIL import Image
    im=Image.open(file);assert im.size==(4800,2535)
    im.thumbnail((1800,960));im.save(out/'preview.png')
    print(variant,file,meta['plotted_depth_rows_checked'],meta['plotted_width_vs_raw_row_max_error_mm'],flush=True)
if __name__=='__main__':draw(sys.argv[1])

