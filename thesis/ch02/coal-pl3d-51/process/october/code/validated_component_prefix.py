"""Read explicitly adopted nonterminal component prefixes; never run a solver.

Parent w/FillF/front remain the original plotting coordinates. Independent
component pressure is the physical pressure coordinate: split parent NaNs are
preserved, never replaced with invented averages. Registry selection is exact,
not a search for a maximum time. Terminal adoption is deliberately unsupported.
"""
from __future__ import annotations
import ast
import contextlib
import copy
import csv
import hashlib
import importlib
import importlib.util
import inspect
import io
import json
from pathlib import Path
import sys
import textwrap
import numpy as np


def read(path):
    return json.loads(Path(path).read_text('utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha(value):
    return hashlib.sha256(np.asarray(value).tobytes()).hexdigest()


def inside(path, root):
    path = Path(path).resolve()
    path.relative_to(Path(root).resolve())
    return path


@contextlib.contextmanager
def original_loader(root, entry):
    """Isolate original restoration-only module names from host solver aliases."""
    dirs = [inside(p, root) for p in entry['loader_directories']]
    names = {p.stem for d in dirs for p in d.glob('*.py')}
    previous_path = sys.path[:]
    previous = {name: sys.modules[name] for name in names if name in sys.modules}
    try:
        for name in names:
            sys.modules.pop(name, None)
        sys.path[:0] = list(map(str, dirs))
        spec = importlib.util.spec_from_file_location('_component_reporting_serializer', entry['serializer'])
        serializer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(serializer)
        yield (serializer, importlib.import_module('finalize_step').restore_verified,
               importlib.import_module('component_restart').restore_components)
    finally:
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(previous)
        sys.path[:] = previous_path


def check_fields(fr, authority, components, nine):
    """Validate component coordinates and their exact saved parent aggregates."""
    n = int(fr.mesh.NumberOfElts)
    parents = np.asarray(authority.parent_ids)
    assert parents.dtype.kind in 'iu' and parents.shape == (len(components),)
    assert np.all((parents >= 0) & (parents < n))
    assert fr.time == authority.time == float.fromhex(nine['time_hex'])
    for key in ('w', 'pFluid', 'pNet', 'wHist', 'LkOff'):
        value = np.asarray(getattr(authority, key))
        assert value.shape == parents.shape and np.isfinite(value).all(), key
        if key != 'pNet':
            assert np.min(value) >= 0, key
    assert np.isfinite(fr.w).all() and np.min(fr.w) >= 0
    width = np.zeros(n, dtype=authority.w.dtype)
    np.add.at(width, parents, authority.w)
    assert np.array_equal(width, fr.w), 'Component storage and parent width disagree'
    fill = np.zeros(n)
    np.add.at(fill, parents, [float(c.exact_area) / fr.mesh.EltArea for c in components])
    parent_fill = np.zeros(n)
    parent_fill[fr.EltChannel] = 1.
    parent_fill[fr.EltTip] = fr.FillF
    assert np.array_equal(fill, parent_fill), 'Original parent fractions changed'
    assert np.array_equal(np.unique(parents), np.sort(fr.EltCrack)), 'Missing physical component'
    unique, count = np.unique(parents, return_counts=True)
    split = unique[count > 1]
    for field in ('pFluid', 'pNet'):
        values = np.asarray(getattr(fr, field))
        assert np.isnan(values[split]).all(), 'Split parent pressure must remain nonauthoritative'
        for node in np.flatnonzero(np.isin(parents, unique[count == 1])):
            assert values[parents[node]] == getattr(authority, field)[node]
    for key, value in dict(component_width=authority.w, component_pressure=authority.pFluid,
                           component_leakoff=authority.LkOff, parent_ids=parents,
                           parent_fill=fill).items():
        assert array_sha(value) == nine['primitive_arrays_sha256'][key], key
    return fill, split


def validated_component_prefix(root, case_id, current_hash, qualified, is_live, cache,
                               current_formal=None, registry_path=None):
    """Return a verified prefix, None for ineligible branches; fail closed on corruption."""
    if qualified or is_live:
        return None
    root = Path(root).resolve()
    registry = Path(registry_path) if registry_path else root / 'verification/validated_component_prefixes.json'
    if not registry.exists():
        return None
    document = read(registry)
    assert document['format'] == 'adopted_component_prefix_reporting_v1'
    entry = document.get('cases', {}).get(case_id)
    if not entry:
        return None
    assert set(entry['superseded_checkpoint_sha256']) == {a['checkpoint_sha256'] for a in entry['ancestors']}
    identity = {k: current_formal.get(k) for k in ('output', 'pid', 'created', 'command')} if current_formal else None
    if identity != entry['superseded_formal_identity']:
        return None
    if current_hash not in [entry['checkpoint_sha256'], *entry['superseded_checkpoint_sha256']]:
        return None
    assert entry['terminal_qualified'] is False
    source = inside(entry['source'], root)
    manifest_path = source / 'manifest.json'
    assert sha(manifest_path) == entry['manifest_sha256']
    manifest = read(manifest_path)
    assert manifest['format'] == 'component_checkpoint_a122'
    assert manifest['legacy_parent_pressure_authoritative_for_split_cells'] is False
    evidence = {str(manifest_path): sha(manifest_path)}
    for name, expected in manifest['files'].items():
        assert Path(name).name == name
        path = inside(source / name, source)
        assert sha(path) == expected, name
        evidence[str(path)] = expected
    for name, expected in entry['evidence_sha256'].items():
        path = inside(name, root)
        assert sha(path) == expected, name
        evidence[str(path)] = expected
    # Rehash code/metadata even on cache hits: unchanged mtime is not authority.
    for name, expected in entry['loader_sha256'].items():
        assert sha(name) == expected, name
        evidence[str(Path(name))] = expected
    assert str(Path(entry['serializer'])) in entry['loader_sha256']
    for directory in entry['loader_directories']:
        for path in inside(directory, root).glob('*.py'):
            assert str(path) in entry['loader_sha256'], 'Unreviewed restoration dependency'
    receipt_path = inside(entry['root_adoption_receipt'], root)
    assert str(receipt_path) in entry['evidence_sha256']
    receipt = read(receipt_path)
    assert receipt['committed'] and receipt['adopted_after_exact_root_review']
    assert receipt['all_physical_fields_unchanged_by_adoption'] and receipt['all_manifest_files_unchanged']
    assert Path(receipt['prefix']).resolve() == source
    assert receipt['manifest_sha256'] == entry['manifest_sha256']
    assert sha(source / 'COMMITTED.json') == receipt['committed_marker_sha256']
    assert read(source / 'COMMITTED.json') == {'manifest_sha256': entry['manifest_sha256']}
    cp = source / 'actual_native_candidate.npz'
    assert sha(cp) == entry['checkpoint_sha256'] == receipt['exact_candidate_npz_sha256']
    assert sha(source / 'accepted_history.csv') == receipt['accepted_history_sha256']
    for ancestor in entry['ancestors']:
        path = inside(ancestor['checkpoint'], root)
        history_path = inside(ancestor['history'], root)
        assert sha(path) == ancestor['checkpoint_sha256']
        assert sha(history_path) == ancestor['history_sha256']
        assert (source / 'accepted_history.csv').read_bytes().startswith(history_path.read_bytes())
        evidence[str(path)] = ancestor['checkpoint_sha256']
        evidence[str(history_path)] = ancestor['history_sha256']
    key = ('component-prefix', case_id, json.dumps(entry, sort_keys=True), tuple(sorted(evidence.items())))
    if key in cache:
        return cache[key]
    with original_loader(root, entry) as (serializer, restore_verified, restore_components):
        restored = restore_verified(source, serializer, entry['manifest_sha256'])
        fr, authority, nine = restored['parent'], restored['authority'], restored['nine_checks']
        components, ledgers = restore_components(authority)
        fill, split = check_fields(fr, authority, components, nine)
        with np.load(cp, allow_pickle=False) as arrays:
            actual = serializer.thaw_object(dict(arrays), read(source / 'actual_native_candidate_schema.json'))
        # Native serialization can renumber array labels, and the committed
        # in-memory restoration promotes only these two metadata fields.
        # Compare complete named content, not a reserialized schema hash.
        unpromoted = copy.deepcopy(fr)
        unpromoted.component_authority.accepted = False
        del unpromoted.component_authority.committed_manifest_sha256
        state_digest = importlib.import_module('exploration_input').state_digest
        assert state_digest(unpromoted) == state_digest(actual), 'Full actual/committed state differs'
        # The committed parent and its actual native result must be the same
        # complete saved fields, apart from explicit commit metadata flags.
        for name in ('w','wHist','pFluid','pNet','FillF','Ffront','LkOff','LkOffTotal',
                     'sgndDist','Tarrival','TarrvlZrVrtx','EltCrack','EltTip','EltChannel'):
            a, b = np.asarray(getattr(actual, name)), np.asarray(getattr(fr, name))
            assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), name
        for name in ('w','wHist','pFluid','pNet','LkOff','parent_ids','component_indices','Tarrival','TarrvlZrVrtx'):
            a, b = np.asarray(getattr(actual.component_authority, name)), np.asarray(getattr(authority, name))
            assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), name
    assert nine['passed'] and len(nine['checks']) == 9 and all(nine['checks'].values())
    assert not nine['numerical_thresholds_changed'] and nine['independent_geometry']['passed']
    assert nine['exact_result_field_identity'] == manifest['exact_result_field_identity']
    assert len(components) == receipt['independent_component_count']
    assert len(ledgers) == receipt['spatial_ledger_count']
    assert float(fr.time) == receipt['authority_time_s']
    cfg, summary = read(source / 'config.json'), read(source / 'original_summary.json')
    from volume_schedule import pumped
    assert case_id == f"z{int(cfg['injection_depth_m'])}"
    seed = summary['seed_time_s']; added = pumped(cfg, fr.time, seed)
    assert 0 <= added < 3.6 - 1.e-7, 'A component terminal needs its own explicit independent terminal adoption'
    history = (source / 'accepted_history.csv').read_bytes()
    previous = (source / 'original_accepted_history.csv').read_bytes()
    assert history.startswith(previous)
    rows = list(csv.DictReader(io.StringIO(history.decode('utf-8-sig'))))
    old_rows = list(csv.DictReader(io.StringIO(previous.decode('utf-8-sig'))))
    assert len(rows) == len(old_rows) + 1 == receipt['history_rows'] == entry['prefix_rows']
    assert float(rows[-1]['time_s']) == fr.time
    maximum_mass_error = 0.
    for row in rows:
        v = pumped(cfg, float(row['time_s']), seed)
        assert abs(v - float(row['pumped_since_seed_m3'])) <= 1.e-10
        expected = summary['seed_volume_m3'] + v
        mass = abs(float(row['volume_m3']) + float(row['leakoff_m3']) - expected) / expected
        assert mass <= 1.e-6
        maximum_mass_error = max(maximum_mass_error, mass)
    volume = float(np.sum(fr.w) * fr.mesh.EltArea)
    leakoff = float(np.sum(fr.LkOffTotal))
    assert abs(volume + leakoff - summary['seed_volume_m3'] - added) / (summary['seed_volume_m3'] + added) <= 1.e-6
    assert abs(volume - float(rows[-1]['volume_m3'])) < 1.e-12
    assert abs(leakoff - float(rows[-1]['leakoff_m3'])) < 1.e-12
    cumulative = read(source / 'independent_cumulative_check.json')
    assert cumulative['passed'] and all(cumulative['checks'].values()) and cumulative['original_nine_unchanged']
    assert abs(added - cumulative['added_from_original_schedule_m3']) < 1.e-10
    active = np.zeros(fr.mesh.NumberOfElts, bool); active[fr.EltCrack] = True
    depth = cfg['injection_depth_m']; front = fr.Ffront.copy(); front[:, [1,3]] = depth-front[:, [1,3]]
    state = dict(nx=fr.mesh.nx, ny=fr.mesh.ny, hx_m=fr.mesh.hx, hy_m=fr.mesh.hy,
        x_m=fr.mesh.CenterCoor[:,0], depth_m=depth-fr.mesh.CenterCoor[:,1],
        fill_fraction=fill, active=active, aperture_m=fr.w, net_pressure_pa=fr.pNet,
        fluid_pressure_pa=fr.pFluid, front_segments_m=front, time_s=fr.time,
        source_actual_x_m=0., source_actual_depth_m=depth,
        component_fluid_pressure_pa=authority.pFluid, component_net_pressure_pa=authority.pNet,
        component_parent_ids=authority.parent_ids)
    info = dict(seed_time_s=seed, seed_volume_m3=summary['seed_volume_m3'], leakoff_m3=leakoff,
        source=str(cp), source_sha256=entry['checkpoint_sha256'], source_run=str(source), config=cfg,
        numerical_variant='adopted_component_nonterminal_prefix', exact_supply_certificate=True,
        current_prefix_elapsed_s=fr.time-seed, current_prefix_added_m3=added, formal_run_claimed=False,
        pressure_coordinate='independent components; split parent pressure remains NaN',
        component_manifest_sha256=entry['manifest_sha256'])
    result = dict(cfg=cfg, seed=seed, elapsed=fr.time-seed, added=added, source=cp,
        source_hash=entry['checkpoint_sha256'], last_accepted=receipt['adopted_utc'],
        last_accepted_clock='root adoption UTC; physical time is in last_history',
        fr=fr, authority=authority, summary=summary, state=state, info=info,
        last_history=rows[-1], terminal_qualified=False, evidence_hashes=evidence,
        maximum_history_mass_error=maximum_mass_error, split_parent_ids=split.tolist())
    cache[key] = result
    return result


def component_metrics(original_metrics, state, info, case, layers, geometry_validator):
    """Use the original metric equations with the actual pressure coordinate only."""
    assert info['numerical_variant'] == 'adopted_component_nonterminal_prefix'
    assert case['status'] != 'completed'
    tree = ast.parse(textwrap.dedent(inspect.getsource(original_metrics)))
    function = tree.body[0]; original = ast.dump(tree, include_attributes=False)
    changed = []
    for node in ast.walk(function):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ('pf','pn'):
                oldkey = 'fluid_pressure_pa' if name == 'pf' else 'net_pressure_pa'
                expected = ast.parse(f'np.asarray(state["{oldkey}"])[active]', mode='eval').body
                assert ast.dump(node.value) == ast.dump(expected), 'Original pressure gate changed'
                changed.append((node, node.value))
                node.value = ast.parse(f'np.asarray(state["component_{oldkey}"])', mode='eval').body
    assert len(changed) == 2
    namespace = dict(original_metrics.__globals__, independent_front_geometry=geometry_validator)
    ast.fix_missing_locations(tree)
    exec(compile(tree, '<original metrics: independent pressure coordinates only>', 'exec'), namespace)
    for node, value in changed:
        node.value = value
    assert ast.dump(tree, include_attributes=False) == original
    result = namespace[function.name](state, info, case, layers)
    assert not result['qualified_volume']
    return result
