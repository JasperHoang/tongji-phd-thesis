"""Incremental selected retained-results figures from audited saved states; never solves PDE.

Default --once writes an independent preview directory. --watch refreshes only
when retained sources change. Display success and terminal qualification
remain separate; pending and user-abandoned depths are not rendered as frames.
It does not modify the original website or any simulation artifact.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import html
import json
import math
import os
import time
import traceback
from pathlib import Path
from datetime import datetime, timezone
import selected_visual_sources_20261031 as sources
import build_retained_results_violin as violin
import build_composite_figure as base
import equal_volume_plot_core as core
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.ticker import MultipleLocator
from PIL import Image

np, plt = core.np, core.plt
OUT = sources.OUTPUT
INK, BLUE, RED = '#20394a', '#0F4D92', '#ac493c'
METRICS = [
    ('max_row_length_m', 'Maximum fracture length', 'Occupied-strip length / m'),
    ('max_column_height_m', 'Maximum fracture height', 'Occupied-strip height / m'),
    ('area_m2', 'Fracture footprint area', 'Fill-fraction area / m²'),
    ('max_aperture_mm', 'Maximum saved aperture', 'Cell-average aperture / mm'),
    ('mean_aperture_footprint_mm', 'Mean aperture over footprint', 'Fracture volume / footprint area / mm'),
    ('elapsed_s', 'Actual injection duration', 'Time after seed / s')]
SUPPLEMENT = [
    ('volume_m3', 'Stored fracture fluid', 'Volume / m³'),
    ('leakoff_m3', 'Cumulative actual leakoff', 'Volume / m³'),
    ('storage_fraction_percent', 'Fraction stored in fracture', 'Fraction / %'),
    ('pnet_max_mpa', 'Maximum net pressure', 'Pressure / MPa'),
    ('minimum_fluid_pressure_mpa', 'Minimum absolute fluid pressure', 'Pressure / MPa'),
    ('target_area_percent', 'Footprint in target coal', 'Area fraction / %')]


def utc():
    return datetime.now(timezone.utc).isoformat()


def save_figure(fig, stem, dpi=300):
    stem.parent.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for extension in ('png', 'pdf', 'svg'):
        path = stem.with_suffix('.' + extension)
        temporary = path.with_name(path.stem + '.tmp.' + extension)
        fig.savefig(temporary, dpi=dpi, facecolor='white')
        temporary.replace(path)
        outputs[extension] = str(path.relative_to(OUT))
    plt.close(fig)
    return outputs


def schedule_text(row):
    schedule = row['planned_schedule']
    seed = row['seed_time_s']
    parts = []
    for i, segment in enumerate(schedule):
        start = max(0., float(segment['start_time_s']) - seed)
        end = (float(schedule[i + 1]['start_time_s']) - seed if i + 1 < len(schedule) else row['elapsed_s'])
        if end > start + 1.e-10:
            parts.append(f"{start:.3f}–{end:.3f} s: {60 * segment['rate_m3_s']:g}")
    return '; '.join(parts) + ' m³/min'


def raster(ax, state, vmax, *, outline=True):
    x, z = state['x_m'], state['depth_m']
    ux, ix = np.unique(x, return_inverse=True); uz, iz = np.unique(z, return_inverse=True)
    hx, hy = float(state['hx_m']), float(state['hy_m'])
    mask = state['active'].astype(bool) & (state['fill_fraction'] > 0)
    grid = np.full((len(uz), len(ux)), np.nan)
    grid[iz[mask], ix[mask]] = state['aperture_m'][mask] * 1000
    cmap = plt.get_cmap('jet').copy(); cmap.set_bad((1, 1, 1, 0))
    artist = ax.pcolormesh(np.r_[ux - hx / 2, ux[-1] + hx / 2],
                           np.r_[uz - hy / 2, uz[-1] + hy / 2], grid,
                           cmap=cmap, norm=Normalize(0., vmax), shading='flat', rasterized=True, zorder=3)
    core.render.clip_artist_to_front(artist, state['front_segments_m'], ax)
    assert artist.get_clip_path() is not None
    # Direct array check protects against accidental normalization or wet-cell
    # rescaling changing the visualized physical field.
    actual = np.asarray(artist.get_array()).reshape(grid.shape)
    assert np.array_equal(actual[np.isfinite(grid)], grid[np.isfinite(grid)])
    extra = [artist]
    if outline:
        line = LineCollection(state['front_segments_m'].reshape(-1, 2, 2),
                              colors=INK, linewidths=.55, zorder=4)
        ax.add_collection(line); extra.append(line)
    return artist, extra


def style_axis(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(direction='out', length=3)
    ax.grid(color='#87939e', linewidth=.4, alpha=.2)


def draw_case(row, state, values, vmax, dpi):
    stem = OUT / 'cases' / row['case_id']
    receipt = stem.with_suffix('.json')
    identity = hashlib.sha256(json.dumps([row['source_sha256'], vmax, row['planned_schedule'], dpi,
                                         'true_w_cell_average_profile_aligned_retained_v3'], sort_keys=True).encode()).hexdigest()
    if receipt.exists() and core.read(receipt).get('identity') == identity and all(stem.with_suffix('.' + s).exists() for s in ('png', 'pdf', 'svg')):
        return core.read(receipt)
    fig, (ax, profile) = plt.subplots(1, 2, figsize=(10.8, 6.8), gridspec_kw={'width_ratios': [4.2, 1.]})
    art, _ = raster(ax, state, vmax)
    xlim, ylim = core.render.footprint_limits(state, row['depth_m'])
    ax.set(xlim=xlim, ylim=(ylim[1], ylim[0]), xlabel='Horizontal distance in fracture plane / m', ylabel='Model depth / m')
    ax.set_aspect('equal'); style_axis(ax)
    ax.scatter([0.], [row['depth_m']], marker='*', s=50, facecolors='white', edgecolors=INK, zorder=5)
    ax.axhline(row['depth_m'], color=INK, lw=.6, ls='--', alpha=.5)
    profiles = [r for r in values['rows'] if r['case_id'] == row['case_id']]
    profile.step([r['max_aperture_mm'] for r in profiles], [r['row_depth_m'] for r in profiles],
                 where='mid', color=BLUE, lw=1.1)
    profile.set(xlim=(0, vmax), ylim=(ylim[1], ylim[0]), xlabel='Row maximum\nwidth / mm')
    profile.set_title('$w(z)=\max_x w$', fontsize=10); style_axis(profile)
    profile.yaxis.tick_right()
    fig.colorbar(art, ax=ax, fraction=.025, pad=.025, label='Saved cell-average aperture / mm')
    fig.suptitle(f"MD {row['depth_m']:.0f} m | Retained simulation result", fontsize=12)
    fig.text(.08, .062, "Rate histories and injection durations differ between cases.", fontsize=7.6, color=INK, wrap=True)
    fig.text(.08, .025, 'Exact saved front and cell-average width; no extrapolation or spatial smoothing.', fontsize=8, color=INK)
    fig.subplots_adjust(left=.085, right=.93, bottom=.17, top=.83, wspace=.33)
    fig.canvas.draw()
    physical_box, profile_box = ax.get_position(), profile.get_position()
    profile.set_position([profile_box.x0, physical_box.y0, profile_box.width, physical_box.height])
    files = save_figure(fig, stem, dpi)
    record = dict(identity=identity, passed=True, files=files, source=row['source'], source_sha256=row['source_sha256'],
                  aperture_definition='saved whole-cell-average w; m converted to mm only',
                  front='exact saved front segments', color_limits_mm=[0., vmax],
                  elapsed_after_seed_s=row['elapsed_s'], added_volume_m3=row['added_volume_m3'],
                  rate_history_m3_min=row['rate_history_m3_min'], rate_schedule=schedule_text(row))
    core.write(receipt, record)
    return record


def curves(values, definitions, name, dpi):
    selected = {r['case_id']: r for r in values['published_rows']}
    positions = values['availability']
    x = np.array([r['injection_depth_m'] for r in positions])
    fig, axes = plt.subplots(3, 2, figsize=(11.7, 10.), sharex=True)
    series = {}
    for ax, (key, title, label) in zip(axes.flat, definitions):
        y = np.array([selected[r['case_id']][key] if r['case_id'] in selected else np.nan for r in positions])
        series[key] = [float(v) if np.isfinite(v) else None for v in y]
        px, py = [], []
        for i, (xx, yy) in enumerate(zip(x, y)):
            if i and xx-x[i-1] > 3.000001: px.append(np.nan); py.append(np.nan)
            px.append(xx); py.append(yy)
        ax.plot(px, py, marker='o', ms=3.2, lw=1.25, color=BLUE)
        for layer in values['layers']:
            if layer['is_target_coal']:
                ax.axvspan(layer['z_top_m'], layer['z_bottom_m'], color='#b95c47', alpha=.12, lw=0)
        ax.set(title=title, ylabel=label, xlim=(1948.5, 2101.5))
        style_axis(ax); ax.xaxis.set_major_locator(MultipleLocator(15))
        if key != 'elapsed_s': ax.set_ylim(bottom=0)
        # Missing depth ticks are visible at the axes floor, not assigned zero.
        missing = [r['injection_depth_m'] for r in positions if r['case_id'] not in selected]
        ax.plot(missing, [.025] * len(missing), 'x', transform=ax.get_xaxis_transform(), color=RED, ms=3)
    for ax in axes[-1]: ax.set_xlabel('Perforation depth / m')
    fig.suptitle(f"Retained simulation results | {len(selected)} depths", fontsize=13)
    fig.text(.08, .045, 'Symbols are retained saved states; gaps larger than 3 m are unconnected. Rate histories and durations differ.', fontsize=9, color=INK)
    fig.text(.08, .022, 'L/H: maximum occupied strip. Mean aperture: saved fracture volume / FillF footprint area; local width maps retain saved w.', fontsize=8, color=INK)
    fig.tight_layout(rect=(.02, .075, 1., .96))
    outputs = save_figure(fig, OUT / name, dpi)
    core.write(OUT / (name + '_series.json'), {'passed': True, 'depths_m': x.tolist(), 'series': series,
                                             'missing_depths_not_zero': True, 'interpolation': False})
    return outputs


def animation(values, vmax):
    selected = {r['case_id']: r for r in values['published_rows']}
    fronts = [s['front_segments_m'] for s in values['states'].values()]
    half = math.ceil(max(60., max(np.max(np.abs(f[:, [0, 2]])) for f in fronts)) / 10) * 10 + 5
    low = math.floor(min(1950., min(f[:, [1, 3]].min() for f in fronts)) / 10) * 10 - 5
    high = math.ceil(max(2100., max(f[:, [1, 3]].max() for f in fronts)) / 10) * 10 + 5
    fig, ax = plt.subplots(figsize=(8.0, 9.2), dpi=120)
    for layer in values['layers']:
        ax.axhspan(layer['z_top_m'], layer['z_bottom_m'], facecolor=base.LITH_COLORS.get(layer['lithology'], '#ddd'), alpha=.3, zorder=0)
        if layer['is_target_coal']:
            ax.axhspan(layer['z_top_m'], layer['z_bottom_m'], xmin=.985, xmax=1., color='#af5036', zorder=1)
    ax.set(xlim=(-half, half), ylim=(high, low), xlabel='Horizontal distance in fracture plane / m', ylabel='Model depth / m')
    ax.set_aspect('equal'); style_axis(ax)
    fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, vmax), cmap='jet'), ax=ax,
                 fraction=.028, pad=.025, label='Saved cell-average aperture / mm')
    caption = fig.suptitle('', fontsize=11, color=INK)
    schedule_label = fig.text(.06, .063, '', fontsize=7.3, color=INK)
    fig.text(.06, .028, 'Each depth is an independent simulation. Exact saved front and width; no interpolated frames.\nOnly retained results are shown; red strip marks target coal.', fontsize=8, color=INK)
    fig.subplots_adjust(left=.12, right=.90, bottom=.14, top=.88)
    frame_dir = OUT / 'frames'; frame_dir.mkdir(exist_ok=True)
    palette = Image.new('P', (1, 1))
    colors = (plt.get_cmap('jet')(np.linspace(0., 1., 192))[:, :3] * 255).astype(np.uint8).tolist()
    colors += (plt.get_cmap('gist_earth')(np.linspace(.15, 1., 48))[:, :3] * 255).astype(np.uint8).tolist()
    # Explicit categorical colors prevent GIF palette quantization from
    # turning the target-coal red strip or missing-depth markers gray.
    colors += [[255, 255, 255], [0, 0, 0], [32, 57, 74], [175, 80, 54],
               [172, 73, 60], [15, 77, 146], [238, 238, 238], [250, 247, 247],
               [248, 238, 238], [240, 226, 226], [224, 215, 202], [204, 204, 204],
               [187, 187, 187], [136, 136, 136], [68, 68, 68], [34, 34, 34]]
    palette.putpalette([v for c in colors for v in c])
    frames, records, artists = [], [], []
    for pos in values['availability']:
        for artist in artists: artist.remove()
        artists = []; cid = pos['case_id']; depth = pos['injection_depth_m']; row = selected.get(cid)
        assert row, 'Only selected saved results may become animation frames'
        if row:
            _, artists = raster(ax, values['states'][cid], vmax)
            point = ax.scatter([0.], [depth], s=24, marker='*', c='white', edgecolors=INK, zorder=5); artists.append(point)
            caption.set_text(f"MD {depth:.0f} m | Retained simulation result\nDisplayed depths: {len(selected)}")
            schedule_label.set_text("Rate histories and injection durations differ between cases.")
        fig.canvas.draw()
        rgb = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
        indexed = rgb.quantize(palette=palette, dither=Image.Dither.NONE); frames.append(indexed)
        indexed.convert('RGB').save(frame_dir / (cid + '.png'))
        records.append(dict(case_id=cid, depth_m=depth, publication_success=bool(row), terminal_qualified=row['terminal_qualified'] if row else False, source_sha256=row['source_sha256'] if row else None,
                            elapsed_s=row['elapsed_s'] if row else None, added_volume_m3=row['added_volume_m3'] if row else None,
                            schedule=schedule_text(row) if row else None))
    plt.close(fig)
    path = OUT / 'Coal_Retained_Depth_Evolution.gif'; tmp = path.with_suffix('.tmp.gif')
    frames[0].save(tmp, save_all=True, append_images=frames[1:], duration=650, loop=0, disposal=2, optimize=False)
    with Image.open(tmp) as decoded:
        assert decoded.n_frames == len(values['availability'])
        for i, frame in enumerate(frames):
            decoded.seek(i)
            assert np.array_equal(np.asarray(decoded.convert('RGB')), np.asarray(frame.convert('RGB')))
    tmp.replace(path)
    core.write(OUT / 'animation_verification.json', dict(passed=True, frame_count=len(frames), publication_success_frames=len(selected), terminal_qualified_frames=values["terminal_qualified_count"],
        missing_frames=0, depth_sorted=True, interpolated_frames=0, decoded_frames_match=True,
        color_limits_mm=[0., vmax], shared_bounds_m=[-half, half, low, high], frames=records))
    return str(path.relative_to(OUT))


def write_table(values):
    by_id = {r['case_id']: r for r in values['published_rows']}
    fields = ['case_id', 'depth_m', 'publication_success', 'terminal_qualified', 'elapsed_s', 'added_volume_m3', 'rate_history_m3_min']
    fields += [d[0] for d in METRICS if d[0] != 'elapsed_s'] + ['mean_saved_cell_aperture_mm']
    fields += [d[0] for d in SUPPLEMENT] + ['source', 'source_sha256']
    with (OUT / 'retained_depth_metrics.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for pos in values['availability']:
            row = by_id.get(pos['case_id'])
            record = {k: row.get(k) for k in fields} if row else {}
            record.update(case_id=pos['case_id'], depth_m=pos['injection_depth_m'], publication_success=bool(row), terminal_qualified=row['terminal_qualified'] if row else False)
            writer.writerow(record)


def build(dpi=300, force=False):
    OUT.mkdir(parents=True, exist_ok=True)
    signature = sources.snapshot_signature()
    old = core.read(OUT / 'manifest.json') if (OUT / 'manifest.json').exists() else {}
    code_hashes = {str(Path(p)): core.sha(Path(p)) for p in (__file__, sources.__file__, violin.__file__, base.__file__)}
    if (not force and old.get('source_signature') == signature and old.get('passed')
            and old.get('plot_code_hashes') == code_hashes
            and all((OUT / p).exists() for p in old.get('figure_sha256', {}))):
        return old
    values, campaign = sources.collect(OUT)
    rows = values['published_rows']; assert rows
    vmax = max(5.5, math.ceil(max(r['max_aperture_mm'] for r in rows) / .5) * .5)
    # Never shrink a previously published shared scale as sources arrive.
    vmax = max(vmax, old.get('color_limits_mm', [0., 0.])[1])
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
                         'svg.fonttype': 'none', 'pdf.fonttype': 42, 'font.size': 10, 'axes.labelcolor': INK,
                         'text.color': INK, 'axes.titleweight': 'normal'})
    case_reports = [draw_case(row, values['states'][row['case_id']], values, vmax, dpi) for row in rows]
    main = curves(values, METRICS, 'Depth_Response_Primary', dpi)
    extra = curves(values, SUPPLEMENT, 'Depth_Response_Supplement', dpi)
    atlas = violin.build(OUT, dpi=dpi, values=values, campaign=campaign, width_limit_mm=vmax)
    gif = animation(values, vmax)
    write_table(values)
    assert sources.snapshot_signature() == signature, 'Qualification changed during render; next pass will refresh'
    assert all(core.sha(Path(r['source'])) == r['source_sha256'] for r in rows)
    assert all(core.sha(Path(p)) == h for p, h in values['audit_file_hashes'].items())
    relative_files = [p for report in case_reports for p in report['files'].values()]
    relative_files += list(main.values()) + list(extra.values())
    relative_files += ['Coal_Retained_MaxWidth_Violins_EN.' + s for s in ('png', 'pdf', 'svg')]
    relative_files += [gif, 'retained_depth_metrics.csv', 'data/width_violin_rows_en.csv']
    relative_files += ['frames/' + p['case_id'] + '.png' for p in values['availability']]
    files = [OUT / p for p in relative_files]
    manifest = dict(passed=True, generated_utc=utc(), qualified_case_count=values['terminal_qualified_count'], publication_success_count=len(rows), planned_case_count=51,
        all_required_positions_completed=False, all_displayed_sources_verified=True, state='retained_results_preview',
        uniform_added_volume_claim=False, seed_excluded=True, same_rate_history=False,
        publication_policy=values['publication_policy'],
        source_signature=signature, builder_sha256=core.sha(Path(__file__)),
        plot_code_hashes=code_hashes,
        source_adapter_sha256=core.sha(Path(sources.__file__)), color_limits_mm=[0., vmax], colormap='jet',
        aperture_definition='saved whole-cell-average w, m→mm only; exact front clip; no interpolation',
        mean_aperture_definition='saved fracture volume / occupied FillF footprint area, m→mm',
        length_height_definition='max row/column sum(FillF) × cell width/height; not front envelope',
        original_page_modified=False, excluded_case_ids=values['explicit_abandoned_case_ids'],
        displayed_depths=[r['depth_m'] for r in rows],
        source_rows=rows, source_state_identities=values['identities'], audit_file_hashes=values['audit_file_hashes'],
        ledger_captured_utc=values['ledger_captured_utc'], case_plots=case_reports,
        primary_curves=main, supplementary_curves=extra, animation=gif,
        atlas_verification=atlas, figure_sha256={str(p.relative_to(OUT)): core.sha(p) for p in files})
    manifest = base.clean(manifest)
    core.write(OUT / 'manifest.json', manifest)
    esc = html.escape
    cards = ''.join(f'<section><h2>{r["depth_m"]:.0f} m</h2><img loading="lazy" src="cases/{r["case_id"]}.png"></section>' for r in rows)
    page = '<!doctype html><html lang="zh"><meta charset="utf-8"><title>保留计算结果独立预览</title><style>body{font:16px/1.6 Arial,"Microsoft YaHei",sans-serif;background:#edf2f4;color:#20394a;margin:30px auto;max-width:1400px}section{background:white;margin:20px 0;padding:24px}img{max-width:100%;display:block;margin:auto}a{color:#087c95}</style>'
    page += f'<h1>保留计算结果：{len(rows)} 个深度</h1><p>排量历史和实际时长逐例不同；展示真实保存裂缝与缝宽。未完成和放弃案例不进入本成果汇总，原始数据保留。原网址未修改。</p><p>更新时间 {utc()} · <a href="retained_depth_metrics.csv">保留结果真实指标表</a></p>'
    for name in ['Coal_Retained_MaxWidth_Violins_EN.png', main['png'], extra['png'], gif]:
        page += '<section><img src="' + name + '"></section>'
    (OUT / 'preview.html').write_text(page + cards + '</html>', encoding='utf-8')
    return manifest


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--watch', action='store_true')
    parser.add_argument('--once', action='store_true'); parser.add_argument('--force', action='store_true')
    parser.add_argument('--dpi', type=int, default=300); parser.add_argument('--interval', type=int, default=90)
    args = parser.parse_args()
    while True:
        try:
            report = build(args.dpi, args.force)
            core.write(OUT / 'status.json', dict(pid=os.getpid(), status='complete' if report['all_required_positions_completed'] else 'watching' if args.watch else 'preview_ready',
                checked_utc=utc(), qualified_case_count=report['qualified_case_count'], generated_utc=report['generated_utc']))
            print(json.dumps({k: report[k] for k in ('generated_utc', 'qualified_case_count', 'state', 'color_limits_mm')}, ensure_ascii=False), flush=True)
            if not args.watch or report['all_required_positions_completed']: return
        except Exception:
            OUT.mkdir(exist_ok=True)
            core.write(OUT / 'status.json', dict(pid=os.getpid(), status='error', checked_utc=utc(), traceback=traceback.format_exc()))
            if not args.watch: raise
        args.force = False
        time.sleep(max(15, args.interval))


if __name__ == '__main__':
    main()
