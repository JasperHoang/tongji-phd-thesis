"""Diagnostic only: audit matrix assembly width without changing the fixed validity rule."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import numpy as np
from handoff_data import R, read_json, read_records, write_json, write_csv
from wet_supply_capture import validate_wet_matrix
rows = []
for item in read_json(R / 'batchH2w/manifest_resumed.json'):
    directory = R / 'batchH2w/capture' / item['run_id']
    for _, entry in read_records(directory / 'index.jsonl'):
        if 'sequence' not in entry or not entry.get('saved'):
            continue
        with np.load(directory / entry['file'], allow_pickle=False) as archive:
            z = {key: archive[key] for key in archive.files}
        strict = validate_wet_matrix(z)
        diagnostic = validate_wet_matrix({**z, 'w': z['wet_assembly_w']})
        rows.append({'run_id': item['run_id'], 'sequence': entry['sequence'],
                     'strict_valid': strict['valid'], 'strict_max_relative_error': strict.get('max_relative_error'),
                     'assembly_width_diagnostic_valid': diagnostic['valid'],
                     'assembly_width_max_relative_error': diagnostic.get('max_relative_error'),
                     'maximum_width_difference_m': float(np.max(np.abs(z['w'] - z['wet_assembly_w']))),
                     'changed_width_cells': int(np.sum(z['w'] != z['wet_assembly_w'])),
                     'accepted_for_primary_analysis': False})
out = R / 'handoff_H1H2/h2_3'
write_csv(out / 'matrix_timing_diagnostic.csv', rows)
write_json(out / 'matrix_timing_diagnostic.json', {
    'systems': len(rows), 'strict_passed': sum(row['strict_valid'] for row in rows),
    'assembly_width_diagnostic_passed': sum(row['assembly_width_diagnostic_valid'] for row in rows),
    'formal_criterion_unchanged': 'Reconstruct using captured supply w, tolerance 1e-12; invalid runs excluded.',
    'diagnostic_is_not_a_replacement_analysis': True,
    'G5': 'not covered by valid wet decomposition; return for review',
    'no_additional_PDE_requested_or_run': True})
