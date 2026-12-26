"""Overlay the current certified branch onto the established 51-card website.

Import-free of publish_equal_volume to avoid cycles with final_visual_sources.
Input is one immutable read of the maintained injection ledger. An inconsistent
row aborts the publication, retaining the prior complete website.
"""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
import psutil
import equal_volume_plot_core as core
from injection_recovery_tracking import merge_formal, recovery_groups, restored_prefix
from accepted_diagnostic_selection import select_terminal
from accepted_component_terminal import select_component_terminal, terminal_component_metrics
from validated_prefix_reporting import validated_prefix
from validated_component_prefix import validated_component_prefix, component_metrics

ROOT = core.ROOT
BASE = ROOT / 'equal_volume_20261030'
LEDGER = ROOT / '独立清单/逐深度注液时长与注液量_20261030_103243.json'


def process_identity(record):
    if not record:
        return None
    try:
        p = psutil.Process(int(record['pid']))
        created = record.get('created', record.get('create_time'))
        command = record.get('command', record.get('cmdline'))
        if created is not None and abs(p.create_time() - created) < .001 and p.cmdline() == command:
            return dict(pid=p.pid, created=p.create_time(), command=p.cmdline())
    except (psutil.Error, KeyError, TypeError, ValueError):
        pass
    return None


def terminal(run):
    paths = [run / 'execution.json', run / 'results/validation.json', run / 'independent_continuation_audit.json']
    if not all(p.exists() for p in paths):
        return False
    execution, validation, audit = map(core.read, paths)
    return bool(execution.get('return_code') == 0 and execution.get('native_reached_target')
                and execution.get('sources_unchanged') and execution.get('native_validation_passed')
                and validation.get('passed') and audit.get('passed') and audit.get('require_terminal'))


def registrations():
    rows = {}
    paths = [BASE / 'launches.json', BASE / 'accelerated_v29/launches.json']
    # Use the same explicit reporting registry as the live injection ledger.
    paths += [ROOT / f'a{n}/formal_launches.json' for n in recovery_groups(ROOT)]
    for path in paths:
        if path.exists():
            merge_formal(rows, core.read(path))
    return rows


def checkpoint_for_run(run, cfg):
    elapsed, added, source, digest = restored_prefix(run, cfg)
    path = Path(source); fr = core.decode(path)
    prefix = core.read(run / 'prefix_certificate.json')
    n = fr.mesh.NumberOfElts
    fill = core.np.zeros(n); fill[fr.EltChannel] = 1.; fill[fr.EltTip] = fr.FillF
    active = core.np.zeros(n, dtype=bool); active[fr.EltCrack] = True
    front = fr.Ffront.copy(); depth = cfg['injection_depth_m']; front[:, [1, 3]] = depth - front[:, [1, 3]]
    state = dict(nx=fr.mesh.nx, ny=fr.mesh.ny, hx_m=fr.mesh.hx, hy_m=fr.mesh.hy,
        x_m=fr.mesh.CenterCoor[:, 0], depth_m=depth-fr.mesh.CenterCoor[:, 1], fill_fraction=fill,
        active=active, aperture_m=fr.w, net_pressure_pa=fr.pNet, fluid_pressure_pa=fr.pFluid,
        front_segments_m=front, time_s=fr.time, source_actual_x_m=0., source_actual_depth_m=depth)
    info = dict(seed_time_s=prefix['original_seed_time_s'], seed_volume_m3=prefix['original_seed_volume_m3'],
        leakoff_m3=float(core.np.sum(fr.LkOffTotal)), source=source, source_sha256=digest,
        source_run=str(run), config=cfg, numerical_variant='validated_current_restored_prefix',
        exact_supply_certificate=True, current_prefix_elapsed_s=elapsed, current_prefix_added_m3=added)
    return state, info


def publication_metrics(state, info, case, layers):
    """Apply the approved strict endpoint identity without changing raw fields.

    The cloned metrics function retains every numeric/pressure/mass gate. Only
    its geometry dependency changes, just as in the independently audited v40
    branch. No edge is discarded, moved, snapped or reconstructed.
    """
    import importlib.util
    import types
    path = ROOT / 'code/accelerated_volume_v40/exact_geometry.py'
    spec = importlib.util.spec_from_file_location('publication_exact_geometry_v40', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    exact = module.validator()
    namespace = dict(core.metrics.__globals__, independent_front_geometry=exact)
    checked_metrics = types.FunctionType(core.metrics.__code__, namespace)
    if info.get('numerical_variant') == 'adopted_component_nonterminal_prefix':
        row = component_metrics(core.metrics, state, info, case, layers, exact)
    elif info.get('numerical_variant') == 'accepted_component_terminal':
        row = terminal_component_metrics(core.metrics, state, info, case, layers, exact)
    else:
        row = checked_metrics(state, info, case, layers)
    row['geometry_audit'].update(endpoint_identity='exact float coordinate equality; no snapping or dropped edges',
        validator_path=str(path), validator_sha256=core.sha(path),
        original_independent_validator_sha256=exact.original_source_sha256)
    return row


def state_for_validated_prefix(retained):
    """Use only the independently audited sealed fields, without interpolation."""
    fr, cfg = retained['fr'], retained['cfg']
    n = fr.mesh.NumberOfElts
    fill = core.np.zeros(n); fill[fr.EltChannel] = 1.; fill[fr.EltTip] = fr.FillF
    active = core.np.zeros(n, dtype=bool); active[fr.EltCrack] = True
    depth = cfg['injection_depth_m']
    front = fr.Ffront.copy(); front[:, [1, 3]] = depth - front[:, [1, 3]]
    state = dict(nx=fr.mesh.nx, ny=fr.mesh.ny, hx_m=fr.mesh.hx, hy_m=fr.mesh.hy,
        x_m=fr.mesh.CenterCoor[:, 0], depth_m=depth-fr.mesh.CenterCoor[:, 1],
        fill_fraction=fill, active=active, aperture_m=fr.w, net_pressure_pa=fr.pNet,
        fluid_pressure_pa=fr.pFluid, front_segments_m=front, time_s=fr.time,
        source_actual_x_m=0., source_actual_depth_m=depth)
    info = dict(seed_time_s=retained['seed'], seed_volume_m3=retained['summary']['seed_volume_m3'],
        leakoff_m3=float(core.np.sum(fr.LkOffTotal)), source=str(retained['source']),
        source_sha256=retained['source_hash'], source_run=str(retained['source'].parents[1]),
        config=cfg, numerical_variant='independently_validated_diagnostic_prefix',
        exact_supply_certificate=True, current_prefix_elapsed_s=retained['elapsed'],
        current_prefix_added_m3=retained['added'], formal_run_claimed=False)
    return state, info


def clip_saved_front_exact(artist, front, ax):
    """Stitch every original edge using exact endpoints, preserving short edges."""
    import numpy as np
    from matplotlib.path import Path as PlotPath
    from matplotlib.patches import PathPatch
    adjacent = {}
    for first, last in np.asarray(front).reshape(-1, 2, 2):
        a, b = tuple(first), tuple(last)
        assert a != b, 'True zero-length saved front edge'
        adjacent.setdefault(a, []).append(b); adjacent.setdefault(b, []).append(a)
    assert all(len(v) == 2 for v in adjacent.values()), 'Saved front is not degree two'
    remaining, components = set(adjacent), []
    while remaining:
        start = min(remaining); current = start; previous = None; points = [start]
        while True:
            choices = adjacent[current]
            nxt = choices[0] if choices[0] != previous else choices[1]
            previous, current = current, nxt
            points.append(current)
            if current == start: break
            assert current not in points[:-1], 'Saved front revisits non-start node'
        assert len(points) >= 4
        remaining.difference_update(points); components.append(np.asarray(points))
    paths = [PlotPath(p, closed=True) for p in components]
    vertices, codes = [], []
    for i, points in enumerate(components):
        nesting = sum(p.contains_point(points[0]) for j, p in enumerate(paths) if j != i)
        relative = points-points[0]
        signed = .5*np.sum(relative[:-1,0]*relative[1:,1]-relative[1:,0]*relative[:-1,1])
        if (signed > 0) != (nesting % 2 == 0): points = points[::-1]
        vertices.extend(points); codes.extend([PlotPath.MOVETO]+[PlotPath.LINETO]*(len(points)-2)+[PlotPath.CLOSEPOLY])
    assert sum(len(p)-1 for p in components) == len(front), 'Every saved edge must remain'
    path = PlotPath(np.asarray(vertices), np.asarray(codes, dtype=np.uint8))
    artist.set_clip_path(PathPatch(path, transform=ax.transData))
    return path


def overlay(legacy_result, cache):
    document, legacy_rows, legacy_states, layers, rejected = legacy_result
    assert not rejected, f'Base publication sources rejected: {rejected}'
    assert len(legacy_rows) == 51
    ledger_bytes = LEDGER.read_bytes()
    ledger = json.loads(ledger_bytes.decode('utf-8-sig'))
    ledger_hash = hashlib.sha256(ledger_bytes).hexdigest()
    assert ledger['row_count'] == 51 and len(ledger['rows']) == 51
    expected_depths = list(range(1950, 2101, 3))
    assert [r['depth_m'] for r in ledger['rows']] == expected_depths
    base_rows = {r['case_id']: r for r in legacy_rows}
    old_cases = {r['case_id']: r for r in document['cases']}
    registered = registrations()
    rows, states = [], {}
    for entry in ledger['rows']:
        cid = entry['case_id']; source = Path(entry['evidence'])
        assert core.sha(source) == entry['source_sha256'], f'{cid}: source hash changed'
        old = base_rows[cid]; registered_row = registered.get(cid)
        is_terminal = entry['status'] == '已验收'
        run = Path(registered_row['output']) if registered_row else None
        diagnostic = select_terminal(ROOT,cid,entry['source_sha256'],registered_row,
                                     bool(process_identity(registered_row)),cache)
        retained = validated_prefix(ROOT,cid,entry['source_sha256'],is_terminal,
                                    bool(process_identity(registered_row)),cache,registered_row)
        component = validated_component_prefix(ROOT,cid,entry['source_sha256'],is_terminal,
                                              bool(process_identity(registered_row)),cache,registered_row)
        component_terminal = select_component_terminal(ROOT,cid,entry['source_sha256'],registered_row,
                                                       bool(process_identity(registered_row)),cache)
        if diagnostic:
            assert is_terminal and source.resolve() == diagnostic['source'].resolve()
            state, info = diagnostic['state'], diagnostic['info']
            case = copy.deepcopy(old_cases[cid]);case['status']='completed'
            row = publication_metrics(state, info, case, layers)
            row['terminal_evidence_kind']='accepted_diagnostic_terminal'
            row['diagnostic_terminal_audit']=diagnostic['audit_path']
        elif component_terminal:
            assert is_terminal and source.resolve() == component_terminal['source'].resolve()
            state, info = component_terminal['state'], component_terminal['info']
            case = copy.deepcopy(old_cases[cid]);case['status']='completed'
            key = ('component-terminal-metrics',component_terminal['source_hash'],
                   component_terminal['info']['terminal_component_audit_sha256'])
            if key not in cache:cache[key] = publication_metrics(state,info,case,layers)
            row = dict(cache[key])
            row['terminal_evidence_kind']='accepted_component_terminal'
            row['component_terminal_audit']=component_terminal['audit_path']
        elif component:
            assert not is_terminal and source.resolve() == component['source'].resolve()
            state, info = component['state'], component['info']
            case = copy.deepcopy(old_cases[cid]); case['status'] = 'partial'
            key = ('component-metrics',component['source_hash'],component['info']['component_manifest_sha256'],
                   hashlib.sha256(json.dumps(layers,sort_keys=True).encode()).hexdigest())
            if key not in cache:cache[key] = publication_metrics(state, info, case, layers)
            row = dict(cache[key])
            row['terminal_evidence_kind'] = 'adopted_component_nonterminal_prefix'
        elif retained:
            assert not is_terminal and source.resolve() == retained['source'].resolve()
            state, info = state_for_validated_prefix(retained)
            case = copy.deepcopy(old_cases[cid]); case['status'] = 'partial'
            row = publication_metrics(state, info, case, layers)
            row['terminal_evidence_kind'] = 'independently_validated_nonterminal_prefix'
        elif source.parent.name == 'accepted_states':
            run = source.parents[2]
            assert registered_row and Path(registered_row['output']).resolve() == run.resolve(), f'{cid}: stale formal branch'
            key = ('current-full', str(run), entry['source_sha256'], is_terminal)
            if key not in cache:
                full_rows = core.tail_records(run / 'capture/accepted_full_index.jsonl', 2 ** 21)
                matches = [r for r in full_rows if r['full_state']['sha256'] == entry['source_sha256']
                           and Path(r['full_state']['path']).resolve() == source.resolve()]
                assert matches, f'{cid}: selected immutable output not in current capture index'
                manifest = core.read(run / 'continuation_manifest.json')
                core.WET_MODES.add(manifest['mode'])
                state, info = core.from_full(run, matches[-1])
                if is_terminal:
                    assert terminal(run), f'{cid}: terminal audit incomplete'
                    audit = core.read(run / 'independent_continuation_audit.json')
                    assert Path(audit['run']).resolve() == run.resolve()
                    assert abs(audit['elapsed_from_original_seed_s'] - entry['accepted_elapsed_s']) < 1.e-7
                    assert abs(matches[-1]['time_s'] - manifest['target_time_s']) < 1.e-7
                case = copy.deepcopy(old_cases[cid]); case['status'] = 'completed' if is_terminal else 'partial'
                row = publication_metrics(state, info, case, layers)
                cache[key] = (row, state)
            row, state = cache[key]; row = dict(row)
            # Re-read flags even with cached immutable arrays; revoked
            # qualification must never be hidden by a rendering cache.
            if is_terminal: assert terminal(run)
        elif source.name == 'checkpoint.npz' and run and (run / 'continuation_manifest.json').exists():
            key = ('current-prefix', str(run), entry['source_sha256'])
            if key not in cache:
                cfg = core.read(run / 'config.json')
                state, info = checkpoint_for_run(run, cfg)
                assert Path(info['source']).resolve() == source.resolve() and info['source_sha256'] == entry['source_sha256']
                case = copy.deepcopy(old_cases[cid]); case['status'] = 'partial'
                cache[key] = (publication_metrics(state, info, case, layers), state)
            row, state = cache[key]; row = dict(row)
            assert not is_terminal
        else:
            # Original validated terminal snapshots and prepared old prefixes
            # remain under their existing verification protocols.
            assert Path(old['source']).resolve() == source.resolve() and old['source_sha256'] == entry['source_sha256']
            assert bool(old['qualified_volume']) == is_terminal
            row, state = dict(old), legacy_states[cid]
        assert abs(row['elapsed_s'] - entry['accepted_elapsed_s']) < 1.e-7, cid
        assert abs(row['added_volume_m3'] - entry['added_injection_m3']) < 1.e-7, cid
        if is_terminal: assert abs(row['added_volume_m3'] - 3.6) < 1.e-7
        cfg_schedule = row['config'].get('injection_schedule',
            [{'start_time_s': row['seed_time_s'], 'rate_m3_s': row['config']['injection_rate_m3_s']}])
        assert cfg_schedule == entry['planned_schedule'], f'{cid}: rate history is not current config'
        live = process_identity(registered_row)
        state_label = '已验收：新增3.6 m³' if is_terminal else '正式计算中' if live else entry['status']
        if not is_terminal and not live and entry['status'] == '正式计算中':
            state_label = '已接受状态保留；当前进程未匹配，等待状态回执'
        row.update(case_id=cid, injection_depth_m=row['depth_m'], qualified_volume=is_terminal,
            original_completed=old.get('original_completed', False),
            planned_final_elapsed_s=entry['planned_final_elapsed_s'],
            continuation_rate_m3_min=entry['tail_rate_m3_min'],
            switch_elapsed_s=entry['switch_elapsed_s'][-1] if entry['switch_elapsed_s'] else None,
            rate_history_m3_min=entry['rate_schedule_m3_min'], planned_schedule=entry['planned_schedule'],
            rate_switch_elapsed_s=entry['switch_elapsed_s'], new_rate_applied=entry['new_rate_applied'],
            run_state=state_label, last_accepted_utc=entry['last_accepted_utc'], live_process=live,
            accepted_state_origin='current_effective_branch_from_injection_ledger')
        rows.append(row); states[cid] = state
    assert len(rows) == 51
    document['metadata']['publication_source_ledger'] = dict(path=str(LEDGER), sha256=ledger_hash,
        captured_utc=ledger['captured_utc'], branch_rule='latest registered creation, exact ledger state; never maximum time')
    document['_publication_ledger_snapshot'] = ledger
    return document, rows, states, layers, []


def schedule_label(row, *, detailed=False):
    if row['original_completed']:
        return '原1.8 m³/min × 120 s，已验收' if not detailed else 'Constant 1.8 m³/min; 0–120 s after seed'
    if detailed:
        segments = row['planned_schedule']; parts = []
        for i, segment in enumerate(segments):
            start = max(0., segment['start_time_s']-row['seed_time_s'])
            end = segments[i+1]['start_time_s']-row['seed_time_s'] if i+1<len(segments) else row['planned_final_elapsed_s']
            parts.append(f'{start:.3f}–{end:.3f} s: {segment["rate_m3_s"]*60:g}')
        return '; '.join(parts) + ' m³/min (planned stages included)'
    switches = ' / '.join(f'{s:.3f}' for s in row['rate_switch_elapsed_s']) or '无'
    return f'已执行 {row["rate_history_m3_min"]} m³/min；后续排量 {row["continuation_rate_m3_min"]:g} m³/min；切换时刻 {switches} s；计划终点 {row["planned_final_elapsed_s"]:.3f} s'
