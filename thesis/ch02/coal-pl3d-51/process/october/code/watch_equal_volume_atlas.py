"""Refresh the English width atlas and depth GIF when a terminal case qualifies."""
import argparse, json, math, os, time, traceback
from datetime import datetime,timezone
from pathlib import Path
import build_equal_volume_violin as violin
import equal_volume_atlas_data as data_source
import build_depth_animation as animation
import equal_volume_plot_core as core
from PIL import Image
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.text import Text
np,plt=core.np,core.plt
ROOT=core.ROOT;BASE=ROOT/'equal_volume_20261030';OUT=BASE/'atlas'

def build_gif(values):
    rows=values['qualified_rows'];metadata=values['metadata'];states=values['states']
    stress_path=ROOT/metadata['stress_field'];assert core.sha(stress_path)==metadata['stress_field_sha256']
    with np.load(stress_path,allow_pickle=False) as z:stress={k:z[k] for k in ('x_m','depth_m','stress_total_pa')}
    fronts=[states[r['case_id']]['front_segments_m'] for r in rows]
    half=max(60.,math.ceil(max(np.max(np.abs(f[:,[0,2]])) for f in fronts)/10)*10+5)
    top=math.floor(min(1950.,min(f[:,[1,3]].min() for f in fronts))/10)*10-5
    bottom=math.ceil(max(2100.,max(f[:,[1,3]].max() for f in fronts))/10)*10+5
    vmax=math.ceil(max(r['max_aperture_mm'] for r in rows)*10)/10
    fig,ax,caption=animation.make_canvas(metadata,values['layers'],(-half,half,top,bottom),vmax,stress,120.)
    for text in fig.findobj(Text):
        old=text.get_text()
        if old=='模型深度 / m':text.set_text('Measured depth / m')
        elif old=='整格平均开度 / mm':text.set_text('Cell-average aperture / mm')
        elif '各深度独立模拟' in old:text.set_text(f'Qualified {len(rows)}/51 depths | Added volume 3.6 m³ | No interpolated frames; rate histories differ')
    frames=[];artists=[];records=[];palette=animation.palette_image()
    frame_dir=OUT/'frames';frame_dir.mkdir(exist_ok=True)
    for row in rows:
        for artist in artists:artist.remove()
        state=states[row['case_id']];x,z=state['x_m'],state['depth_m'];ux,ix=np.unique(x,return_inverse=True);uz,iz=np.unique(z,return_inverse=True)
        hx,hy=float(state['hx_m']),float(state['hy_m']);mask=state['active'].astype(bool)&(state['fill_fraction']>0)
        raster=np.full((len(uz),len(ux)),np.nan);raster[iz[mask],ix[mask]]=state['aperture_m'][mask]*1000
        cmap=plt.get_cmap('rainbow').copy();cmap.set_bad((1,1,1,0))
        art=ax.pcolormesh(np.r_[ux-hx/2,ux[-1]+hx/2],np.r_[uz-hy/2,uz[-1]+hy/2],raster,cmap=cmap,norm=Normalize(0,vmax),zorder=3)
        animation.clip_artist_to_front(art,state['front_segments_m'],ax);assert art.get_clip_path() is not None
        line=LineCollection(state['front_segments_m'].reshape(-1,2,2),colors='#1e3446',linewidths=.65,zorder=4);ax.add_collection(line)
        point=ax.scatter([0.],[row['depth_m']],s=20,c='white',edgecolors='#1e3446',zorder=5);artists=[art,line,point]
        tail='constant 1.8' if row['original_completed'] else f"1.8 → {row['continuation_rate_m3_min']:g}"
        caption.set_text(f"MD {row['depth_m']:.0f} m | {row['elapsed_s']:.3f} s | Added 3.6 m³\nQ = {tail} m³/min | Qualified {len(rows)}/51 depths")
        fig.canvas.draw();rgb=Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy())
        indexed=rgb.quantize(palette=palette,dither=Image.Dither.NONE);frames.append(indexed)
        indexed.convert('RGB').save(frame_dir/(row['case_id']+'.png'))
        records.append({k:row[k] for k in ('case_id','depth_m','elapsed_s','added_volume_m3','source','source_sha256','continuation_rate_m3_min','switch_elapsed_s')})
    plt.close(fig)
    target=OUT/'Coal_3p6m3_Layered_Depth_EN.gif';tmp=OUT/'Coal_3p6m3_Layered_Depth_EN.tmp.gif'
    frames[0].save(tmp,save_all=True,append_images=frames[1:],duration=500,loop=0,disposal=2,optimize=False)
    with Image.open(tmp) as decoded:
        assert decoded.n_frames==len(frames)
        for i,frame in enumerate(frames):
            decoded.seek(i);assert np.array_equal(np.asarray(decoded.convert('RGB')),np.asarray(frame.convert('RGB')))
    for r in rows:assert core.sha(Path(r['source']))==r['source_sha256']
    tmp.replace(target)
    core.write(OUT/'animation_verification.json',{'passed':True,'frame_count':len(rows),'interpolated_frames':0,
        'same_rate_history':False,'target_added_volume_m3':3.6,'source_frames':records,
        'stress_field_sha256':metadata['stress_field_sha256'],'decoded_frames_match':True})
    return target

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--once',action='store_true');args=parser.parse_args();previous=None
    if (OUT/'manifest.json').exists() and (OUT/'render_metadata_width_en.json').exists():
        saved=core.read(OUT/'render_metadata_width_en.json')
        if saved.get('passed') and core.read(OUT/'manifest.json').get('passed'):
            previous=[(r['case_id'],r['original_source_sha256']) for r in saved['source_states']]
    while True:
        try:
            comparison=core.read(BASE/'comparison.json');signature=[(r['case_id'],r['source_sha256']) for r in comparison['source_rows'] if r['qualified_volume']]
            if signature!=previous:
                OUT.mkdir(exist_ok=True);report=violin.build(OUT,dpi=300);values=data_source.LAST_VALUES
                gif=build_gif(values)
                images=[(OUT/'Coal_3p6m3_MaxWidth_Violins_EN.png').relative_to(ROOT).as_posix(),gif.relative_to(ROOT).as_posix()]
                core.write(OUT/'manifest.json',{'passed':True,'generated_utc':datetime.now(timezone.utc).isoformat(),
                    'qualified_case_count':report['completed_case_count'],'images':images,
                    'target_added_volume_m3':3.6,'same_rate_history':False,'figure_sha256':{p:core.sha(ROOT/p) for p in images}})
                previous=signature
            core.write(ROOT/'verification/equal_volume_atlas_status.json',{'pid':os.getpid(),'status':'watching','updated_utc':datetime.now(timezone.utc).isoformat(),'qualified_count':len(signature)})
        except Exception:
            core.write(ROOT/'verification/equal_volume_atlas_status.json',{'pid':os.getpid(),'status':'error','updated_utc':datetime.now(timezone.utc).isoformat(),'traceback':traceback.format_exc()})
            if args.once:raise
        if args.once:return
        time.sleep(120)

if __name__=='__main__':main()
