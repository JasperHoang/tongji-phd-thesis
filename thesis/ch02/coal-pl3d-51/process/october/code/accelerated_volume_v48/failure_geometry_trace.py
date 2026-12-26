"""Passive bounded snapshots at both geometry rejection sites; no return changes."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import numpy as np

geometry_context = None


def install(output):
    import incremental_edge_front as edge
    import incremental_front_contract as contract
    reconstruct0 = edge.reconstruct_from_increment
    derive0 = contract.derive_native_fields
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    seen = set()
    current = {}

    def capture(phase, error, old, delta, raw=None):
        reason = str(error)
        category = re.sub(r'Cell \d+', 'Cell <id>', reason.split(':', 1)[0])
        key = (phase, category)
        if key in seen or len(seen) >= 8:
            return
        seen.add(key)
        number = len(seen) - 1
        try:
            arrays = {}
            def encode(value, name):
                if isinstance(value, np.ndarray):
                    if value.dtype.hasobject:
                        return {'omitted_object_array': True}
                    arrays[name] = value.copy()
                    return {'array': name, 'dtype': value.dtype.str, 'shape': list(value.shape)}
                if isinstance(value, np.generic):
                    return encode(value.item(), name)
                if value is None or isinstance(value, (str, int, bool)):
                    return value
                if isinstance(value, float):
                    return value if np.isfinite(value) else {'nonfinite': repr(value)}
                if isinstance(value, dict):
                    return {str(k): encode(v, name + '.' + str(k)) for k, v in value.items()}
                if isinstance(value, (tuple, list)):
                    return [encode(v, name + '.' + str(i)) for i, v in enumerate(value)]
                if hasattr(value, 'exterior'):
                    return encode(np.asarray(value.exterior.coords), name + '.exterior')
                return {'omitted_type': type(value).__name__}
            old_values = {k: v for k, v in vars(old).items() if k != 'mesh'}
            metadata = {
                'created_utc': datetime.now(timezone.utc).isoformat(), 'phase': phase,
                'reason': reason, 'diagnostic_only': True, 'original_exception_reraised': True,
                'scientific_arrays_modified': False, 'old': encode(old_values, 'old'),
                'mesh': encode(vars(old.mesh), 'mesh'), 'delta': encode(delta, 'delta'),
                'raw': encode(raw, 'raw'), 'failure_frames': [],
            }
            tb = error.__traceback__
            # Only numerical local data, never stack objects or source mutations.
            allowed = {'cell', 'edge', 'unique', 'points', 'edge_crossings', 'multiple_edges',
                       'p0', 'p1', 'roots', 'samples', 'scale', 'tol', 'max_delta',
                       'partial', 'fill', 'vertices', 'front', 'front_cells', 'area_tol',
                       'channel', 'normals', 'zero', 'l', 'alpha'}
            while tb is not None:
                frame = tb.tb_frame
                values = {k: v for k, v in frame.f_locals.items() if k in allowed}
                metadata['failure_frames'].append({
                    'file': frame.f_code.co_filename, 'function': frame.f_code.co_name,
                    'line': tb.tb_lineno, 'locals': encode(values, 'frame' + str(len(metadata['failure_frames'])))})
                tb = tb.tb_next
            if geometry_context is not None:
                metadata['attempt'] = encode(geometry_context.attempt, 'attempt')
                metadata['active'] = encode(geometry_context.active, 'active')
            path = output / f'rejected_{number:03d}.npz'
            np.savez_compressed(path, **arrays)
            metadata['npz_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
            path.with_suffix('.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        except Exception as diagnostic_error:
            # Diagnostics must never replace a scientific rejection.
            try:
                with (output/'capture_errors.jsonl').open('a', encoding='utf-8') as f:
                    f.write(json.dumps({'phase': phase, 'reason': reason, 'capture_error': repr(diagnostic_error)})+'\n')
            except Exception:
                pass

    def reconstruct(old, delta):
        current.clear()
        current.update(old=old, delta=delta)
        try:
            raw = reconstruct0(old, delta)
        except edge.UnsupportedGeometry as error:
            capture('reconstruct', error, old, delta)
            raise
        current['raw'] = raw
        return raw

    def derive(old, raw):
        try:
            return derive0(old, raw)
        except edge.UnsupportedGeometry as error:
            delta = current.get('delta') if current.get('old') is old and current.get('raw') is raw else None
            capture('derive_native_fields', error, old, delta, raw)
            raise

    edge.reconstruct_from_increment = reconstruct
    contract.derive_native_fields = derive

    def uninstall():
        assert edge.reconstruct_from_increment is reconstruct
        assert contract.derive_native_fields is derive
        edge.reconstruct_from_increment = reconstruct0
        contract.derive_native_fields = derive0
        current.clear()
    return uninstall
