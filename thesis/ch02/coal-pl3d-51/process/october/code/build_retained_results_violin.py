"""English width-violin atlas using the current B106 width-mode algorithm.

Violin span and color encode the maximum saved whole-cell-average aperture in
each depth row. All aperture colorbars are omitted. Coal L/H retain the original
FillF occupied-strip definitions; source states and physical fronts are intact.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import math
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator, MultipleLocator
import numpy as np

import build_composite_figure as base
from equal_volume_atlas_data import collect_qualified

ROOT = Path(__file__).resolve().parents[1]
INK = "#20394a"
EN_UNITS = {
    "Taiyuan Fm regional context": "Taiyuan\nFm.",
    "Taiyuan–Benxi transition": "Taiyuan–\nBenxi",
    "Taiyuan–Benxi transition roof": "Coal-group\nroof",
    "No.8+9 target coal interval": "Coal\nNos. 8+9",
    "Benxi regional floor context": "Coal-group\nfloor",
    "Benxi Fm regional context": "Benxi\nFm.",
    "Basal Benxi regional context": "Basal\nBenxi"}
EN_LITH = {"coal": "Coal", "mudstone": "Mudstone", "sandy_mudstone": "Sandy mudstone",
    "siltstone": "Siltstone", "fine_sandstone": "Fine sandstone",
    "carbonaceous_mudstone": "Carbonaceous mudstone", "limestone": "Limestone",
    "bauxitic_mudstone": "Bauxitic mudstone", "argillaceous_parting": "Mudstone parting",
    "sandy_parting": "Sandy parting"}


def build(output: Path, dpi: int = 300, *, values=None, campaign=None, width_limit_mm=None):
    # Explicit inputs let an audited recovery-aware publisher reuse the exact
    # established figure layout without changing the live publisher or sources.
    if campaign is None:
        campaign = base.read_json(ROOT / "equal_volume_20261030/summary.json")
    if values is None:
        values = collect_qualified(ROOT, campaign, smoke=False)
    if not values["metrics"]:
        raise ValueError("No verified target state available")
    target = 3.6
    ref, insets = base.reference_modules()
    reference_hashes = {}
    for name in ("plot_length_height.py", "inset_layout.py"):
        actual = base.INSET_SOURCE / name
        retained = base.REFERENCE / name
        if actual.read_bytes() != retained.read_bytes():
            raise ValueError("Retained reference is no longer identical to the requested source: " + name)
        reference_hashes[str(actual)] = base.hash_file(actual)
    base.UNIT_NAMES = EN_UNITS
    data = base.make_dataset(ref, values)
    profile, field_metadata = base.well_profile(values["configs"][0], values["layers"], ROOT, smoke=False)
    count, planned = len(data.cases), len(values["availability"])
    missing = [r for r in values["availability"] if not r["eligible_target_state"]]
    selected = []
    for case_id, _, side in base.select_insets(values):
        z = next(row["injection_depth_m"] for row in values["metrics"] if row["case_id"] == case_id)
        layer = next((r for r in values["layers"] if r["z_top_m"] <= z < r["z_bottom_m"]), values["layers"][-1])
        selected.append((case_id, EN_LITH.get(layer["lithology"], "Representative fracture"), side))
    insets.inset_label = lambda name, depth: f"{name}\nPerforation: {depth:.0f} m"
    peak_width = max(r["max_aperture_mm"] for r in values["metrics"])
    width_limit = math.ceil(peak_width / .5) * .5 if width_limit_mm is None else float(width_limit_mm)
    if width_limit < peak_width:
        raise ValueError("Shared aperture scale clips a real maximum")
    extent_limit = max(40., math.ceil(max(r[k] for r in values["metrics"]
                                       for k in ("L_max_fill_mean_m", "H_max_fill_mean_m")) * 1.18 / 20) * 20)
    cfg = replace(ref.PlotConfig(), dpi=dpi, font_scale=1.16,
        font_families=("Arial", "DejaVu Sans"), violin_quantity="width",
        width_cmap="jet", width_limits_mm=(0., width_limit), width_in=16.,
        strata_in=.62, track_in=1.36, right_in=.72, main_in=4.25,
        bottom_panel_in=1.55, top_in=.95, bottom_margin_in=.85, row_gap_in=.85,
        stress_color_limits_MPa=(32.,43.), stress_axis_MPa=(30.,45.),
        young_axis_GPa=(4.,22.), length_axis_m=(0.,extent_limit),
        insets=tuple(selected), inset_scale_in_per_m=.014,
        inset_symmetric_offset=False, inset_max_extra_spacing_MD=130.)
    original_spec = ref.violin_spec
    ref.violin_spec = lambda c: replace(original_spec(c),
        title="(b) Row-wise maximum fracture width, $w(z)$, and representative geometries",
        legend_label="Violin span: $w(z)$", colorbar_label="Fracture width (mm)",
        lobe_label="Two width peaks in the injection column")
    ref.configure_style(cfg)
    W = cfg.width_in
    H = cfg.bottom_margin_in + cfg.bottom_panel_in + cfg.row_gap_in + cfg.main_in + cfg.top_in
    rect = lambda x,y,w,h: [x/W,y/H,w/W,h/H]
    ym = cfg.bottom_margin_in + cfg.bottom_panel_in + cfg.row_gap_in
    xt = cfg.left_in + cfg.strata_in
    xm = xt + cfg.track_in
    mw = W - xm - cfg.right_in
    fig = plt.figure(figsize=(W,H))
    ax_s = fig.add_axes(rect(cfg.left_in,ym,cfg.strata_in,cfg.main_in))
    ax_g = fig.add_axes(rect(xt,ym,cfg.track_in,cfg.main_in),sharey=ax_s)
    ax_b = fig.add_axes(rect(xm,ym,mw,cfg.main_in),sharey=ax_s)
    ax_c = fig.add_axes(rect(xm,cfg.bottom_margin_in,mw,cfg.bottom_panel_in),sharex=ax_b)
    ax_leg = fig.add_axes(rect(.05,.22,xm-.18,ym-.9))
    lo = min([1950.] + [r["front_top_depth_m"] for r in values["metrics"]]) - 4
    hi = max([2100.] + [r["front_bottom_depth_m"] for r in values["metrics"]]) + 4
    xlim = (1948.5,2101.5)
    scale = cfg.violin_fill_of_spacing * 3. / width_limit
    for layer in values["layers"]:
        ax_s.add_patch(Rectangle((0,layer["z_top_m"]),1,layer["z_bottom_m"]-layer["z_top_m"],
            facecolor=base.LITH_COLORS.get(layer["lithology"],"#ccc"),edgecolor="white",lw=.18))
        if layer["is_target_coal"]:
            ax_s.add_patch(Rectangle((.82,layer["z_top_m"]),.18,layer["z_bottom_m"]-layer["z_top_m"],
                                    facecolor="#af5036",edgecolor="none"))
    for stratum in data.strata:
        required_height = (stratum.name.count("\n")+1)*8.*1.2+3.
        if (stratum.bottom_MD_m-stratum.top_MD_m)/(hi-lo)*cfg.main_in*72 >= required_height:
            ax_s.text(.46,(stratum.top_MD_m+stratum.bottom_MD_m)/2,stratum.name,
                      ha="center",va="center",fontsize=8.,color=INK)
    ax_s.set(xlim=(0,1),ylim=(hi,lo),xticks=[])
    ax_s.set_ylabel("Model depth (m)",fontsize=11,color=INK)
    ax_s.yaxis.set_major_locator(MultipleLocator(20))
    ax_s.yaxis.set_minor_locator(MultipleLocator(10))
    ax_s.text(.5,1.025,"Strata /\nlithology",transform=ax_s.transAxes,ha="center",va="bottom",fontsize=9.)
    ref.draw_layer_background(ax_g,data,lo,hi,cfg)
    ref.draw_strata_lines(ax_g,data,lo,hi,cfg)
    z = np.array([r["depth_m"] for r in profile])
    stress = np.array([r["stress_total_MPa"] for r in profile])
    young_values = np.array([r["E_original_layer_GPa"] for r in profile])
    ax_g.plot(stress,z,color="#25343f",lw=1.)
    ax_g.set_xlim(min(30.,math.floor(stress.min())),max(45.,math.ceil(stress.max())))
    ax_g.xaxis.set_major_locator(MaxNLocator(3))
    ax_g.set_xlabel("Wellbore $\\sigma_{h,\\min}$\n(MPa)",fontsize=10.)
    ax_g.tick_params(axis="y",left=False,labelleft=False)
    ax_g.grid(axis="x",color="#697986",alpha=.2,lw=.35)
    young = ax_g.twiny()
    young.plot(young_values,z,color="#078573",lw=.9)
    young.set(xlim=(4,22),xticks=[5,10,15,20])
    young.set_xlabel("Layer-table static $E$\n(GPa)",fontsize=10.,color="#078573",labelpad=4)
    young.tick_params(axis="x",colors="#078573")
    rendered = ref.draw_main(ax_b,data,lo,hi,xlim,scale,cfg)
    if missing:
        ax_b.scatter([r["injection_depth_m"] for r in missing],[r["injection_depth_m"] for r in missing],
                     marker="x",s=14,lw=.65,color="#a23f36",zorder=8)
    ax_b.set_ylim(hi,lo)
    # Verify actual plotted widths against row profiles independently recovered
    # from the saved NPZ fields, rather than accepting a mode label alone.
    polys = [c for c in ax_b.collections if isinstance(c,PolyCollection)]
    if len(polys) != 1:
        raise ValueError("Cannot identify the actual violin-row collection")
    expected, centers = [], []
    for case in data.cases:
        path = next(Path(r["source_npz"]) for r in values["metrics"] if r["case_id"]==case.case_id)
        raw = base.load_state(path)
        nx,ny = int(raw["nx"]),int(raw["ny"])
        order = np.argsort(raw["depth_m"].reshape(ny,nx)[:,0])
        active = raw["active"].reshape(ny,nx)[order].astype(bool)
        widths = raw["aperture_m"].reshape(ny,nx)[order] * 1000
        occupied = raw["fill_fraction"].reshape(ny,nx)[order].sum(axis=1)>1.e-12
        expected.extend(np.max(np.where(active,widths,0.),axis=1)[occupied])
        centers.extend([case.injection_MD_m]*int(occupied.sum()))
    paths = polys[0].get_paths()
    measured = np.array([np.ptp(path.vertices[:,0])/scale for path in paths])
    error = float(np.max(np.abs(measured-np.asarray(expected))))
    if len(paths)!=len(expected) or error>1.e-9:
        raise ValueError("Plotted violin widths do not equal actual depth-row maximum apertures")
    metrics = {r["case_id"]:r for r in values["metrics"]}
    ref.draw_layer_background(ax_c,data,*xlim,cfg,vertical=True)
    ref.draw_strata_lines(ax_c,data,*xlim,cfg,vertical=True)
    depth = [r["injection_depth_m"] for r in values["availability"]]
    series = {}
    for key,label,colour,linestyle in (
        ("L_max_fill_mean_m","$L_{\\max}$",cfg.length_color,"-"),
        ("H_max_fill_mean_m","$H_{\\max}$",cfg.height_color,"--"),
        ("L_left_fill_mean_m","Left at $L_{\\max}$ row",cfg.left_half_color,"-."),
        ("L_right_fill_mean_m","Right at $L_{\\max}$ row",cfg.right_half_color,":")):
        ys = [metrics[r["case_id"]][key] if r["case_id"] in metrics else np.nan for r in values["availability"]]
        px,py=[],[]
        for i,(xx,yy) in enumerate(zip(depth,ys)):
            if i and xx-depth[i-1]>3.000001:px.append(np.nan);py.append(np.nan)
            px.append(xx);py.append(yy)
        ax_c.plot(px,py,color=colour,ls=linestyle,lw=1.5 if key.startswith(("L_max","H_max")) else 1.2,
                  marker="o",ms=3,label=label)
        series[key] = ys
    ax_c.set(xlim=xlim,ylim=(0,extent_limit))
    ax_c.grid(color="#72818c",alpha=.25,lw=.35)
    ax_c.xaxis.set_major_locator(MultipleLocator(15))
    ax_c.yaxis.set_major_locator(MaxNLocator(4))
    ax_c.yaxis.tick_right()
    ax_c.yaxis.set_label_position("right")
    ax_c.set_ylabel("Fracture length / height (m)",fontsize=11.)
    ax_c.set_xlabel("Perforation depth (m)",fontsize=11.)
    ax_c.set_title("(c) Length and height versus perforation depth",loc="left",fontsize=11.,pad=5,color=INK)
    ax_c.legend(ncol=2,fontsize=8.5,loc="lower right",bbox_to_anchor=(1,1.01),frameon=False,handlelength=2.4)
    ax_leg.set_axis_off()
    handles = [Patch(facecolor=plt.get_cmap("jet")(.62),edgecolor=INK,label="Violin span: $w(z)$ (mm)"),
        Line2D([],[],color=INK,ls="--",label="Perforation depth (1:1)"),
        Line2D([],[],color="black",marker="o",ls="none",ms=3,label="Injection-column peak width"),
        Line2D([],[],color="#d01c8b",marker="o",mfc="none",ls="none",ms=5,label="Two injection-column peaks"),
        Patch(facecolor="#af5036",label="Target coal (red strip)"),
        Patch(facecolor="#ded5c1",label="Layer-stress background")]
    ax_leg.legend(handles=handles,loc="upper left",fontsize=8.3,frameon=True,handlelength=1.8,borderpad=.65)
    for ax in (ax_s,ax_g,young,ax_b,ax_c):
        ref.style_spines(ax)
    placed,collisions,attempts = [],[],[]
    for number in (len(selected),4,3,2):
        subset = selected if number>=len(selected) else [selected[i] for i in np.unique(np.rint(np.linspace(0,len(selected)-1,number)).astype(int))]
        for inset_scale in (.014,.012,.010,.008):
            trial = replace(cfg,insets=tuple(subset),inset_scale_in_per_m=inset_scale)
            axes_before,texts_before = list(fig.axes),list(ax_b.texts)
            try:
                placed,collisions = insets.draw_insets(fig,ax_b,data,scale,trial,
                    shared_scale=(ref.violin_spec(trial).cmap,Normalize(0,width_limit)))
                attempts.append({"count":len(subset),"scale_in_per_m":inset_scale,"collisions":collisions})
                if collisions:
                    raise ValueError("Inset collisions")
                break
            except (RuntimeError,ValueError) as failure:
                for ax in list(fig.axes):
                    if ax not in axes_before:ax.remove()
                for text in list(ax_b.texts):
                    if text not in texts_before:text.remove()
                attempts.append({"count":len(subset),"scale_in_per_m":inset_scale,"error":str(failure)})
                placed,collisions = [],[]
        if placed:break
    if not placed:
        raise RuntimeError("No valid representative-inset layout")
    ref.break_lines_under_text(fig,ax_b)
    fig.text(.025,.99,"(a) Stratigraphy and near-well geomechanics",va="top",fontsize=12.,color=INK)
    fig.text(.19,.043,f"Retained simulation results; rate histories / durations differ; displayed states: {count}. Gaps >3 m are unconnected.",fontsize=9.,color=INK)
    fig.text(.19,.024,f"$w(z)$ (mm): row-wise maximum cell-average width. Violin span and color share the 0–{width_limit:g} mm scale.",fontsize=8.5,color="#566b7a")
    fig.text(.19,.007,"L/H use occupied-strip measures. Insets preserve saved fronts and a common 1:1 scale. Layer-table E is displayed; solver E is uniform.",fontsize=8.,color="#566b7a")
    fig.canvas.draw()
    chinese = [t.get_text() for t in fig.findobj(Text) if re.search(r"[\u3400-\u9fff]",t.get_text())]
    colorbar_axes = [ax for ax in fig.axes if hasattr(ax,"_colorbar")]
    if chinese or colorbar_axes:
        raise ValueError(f"English/colorbar requirement failed: {chinese}; colorbar axes={len(colorbar_axes)}")
    if any(abs(r["display_in_per_m_x"]-r["display_in_per_m_y"])>1.e-10 for r in placed):
        raise ValueError("Physical inset aspect ratios changed")
    renderer = fig.canvas.get_renderer()
    frame = fig.bbox
    clipped = []
    undrawn_tick_labels = set()
    for axis_owner in fig.axes:
        for axis in (axis_owner.xaxis,axis_owner.yaxis):
            low,high = sorted(axis.get_view_interval())
            for tick in [*axis.get_major_ticks(),*axis.get_minor_ticks()]:
                # Matplotlib creates ticks beyond the viewport but does not
                # draw them. They must not count as clipped exported text.
                if not axis_owner.axison or not low-1.e-9 <= tick.get_loc() <= high+1.e-9:
                    undrawn_tick_labels.update((tick.label1,tick.label2))
    for text in fig.findobj(Text):
        if not text.get_visible() or not text.get_text().strip():
            continue
        if text in undrawn_tick_labels:
            continue
        if text.axes is not None and not text.axes.get_visible():
            continue
        bounds = text.get_window_extent(renderer)
        if bounds.x0 < -.75 or bounds.x1 > frame.x1+.75 or bounds.y0 < -.75 or bounds.y1 > frame.y1+.75:
            clipped.append(text.get_text())
    if clipped:
        raise ValueError("Text extends outside exported canvas: " + repr(clipped))
    output.mkdir(parents=True,exist_ok=True)
    stem = output / "Coal_Retained_MaxWidth_Violins_EN"
    for suffix in ("png","pdf","svg"):
        fig.savefig(stem.with_suffix("."+suffix),dpi=dpi,facecolor="white")
    plt.close(fig)
    base.write_csv(output/"data/width_violin_rows_en.csv",values["rows"])
    metadata = {"generated_utc":datetime.now(timezone.utc).isoformat(),"language":"en",
        "violin_quantity":"width","width_definition":"w(z)=max_x(saved whole-cell-average aperture), mm",
        "all_aperture_colorbars_removed":True,"colorbar_axes_count":0,"non_English_CJK_text_count":len(chinese),
        "text_clipped_by_canvas":clipped,
        "plotted_width_vs_raw_row_max_error_mm":error,"plotted_depth_rows_checked":len(expected),
        "width_limits_mm":[0,width_limit],"horizontal_violin_scale_per_mm":scale,
        "maximum_violin_span_as_fraction_of_depth_spacing":float(measured.max()*scale/3),
        "publication_success_count":count,"terminal_qualified_count":values["terminal_qualified_count"],"displayed_case_count":planned,"all_displayed_sources_verified":count==planned,
        "reference_source_hashes":reference_hashes,"raw_sources_unchanged":all(r["unchanged"] for r in values["identities"]),
        "source_states":values["identities"],"field_provenance":field_metadata,
        "insets":placed,"inset_collisions":collisions,"layout_attempts":attempts,
        "panel_c_series":series,"PDE_results_interpolated":0,"passed":True,
        "figure_files":{stem.with_suffix("."+s).name:base.hash_file(stem.with_suffix("."+s)) for s in ("png","pdf","svg")}}
    base.write_json(output/"render_metadata_width_en.json",metadata)
    return metadata


