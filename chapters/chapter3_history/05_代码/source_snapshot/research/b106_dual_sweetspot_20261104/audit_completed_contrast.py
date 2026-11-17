"""Check the complete stress-contrast production stage before interpreting it."""
from pathlib import Path
import json
import hashlib
import datetime
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'outputs'
TAB = OUT/'main/tables'


def main():
    jobs = json.loads((ROOT/'job_manifest.json').read_text('utf-8'))
    selected = [j for j in jobs if j['id'].startswith('contrast_') and j['kind'] == 'coupled']
    assert len(selected) == 60
    quality = []
    for job in selected:
        row = json.loads((OUT/'jobs'/job['id']/'row.json').read_text('utf-8'))
        summary = json.loads((OUT/job['batch']/row['run']/'summary.json').read_text('utf-8'))
        qc = summary['checks']
        assert row['status'] == 'ok'
        assert max(qc['mass_err'], qc['fm_err']) <= 1e-6
        assert qc['max_lin_residual'] <= 1e-8
        quality.append(qc)
    independent = pd.read_csv(TAB/'independent_contrast_matching_30.csv').set_index(['case_id', 'lambda_value']).sort_index()
    complete = pd.read_csv(TAB/'contrast_30.csv').set_index(['case_id', 'lambda_value']).sort_index()
    assert len(complete) == 30 and complete.index.is_unique
    for column in ['A_p_m2', 'g_c', 'g_inj', 'M']:
        assert np.allclose(independent[column], complete[column], rtol=1e-12, atol=1e-12), column
    assert np.array_equal(independent.dss_class.eq('双甜点'), complete.dual)
    assert np.allclose(complete.eta_C, complete.Np_actual_m3/complete.Np_infinite_m3)
    result = {
        'checked_at': datetime.datetime.now().isoformat(timespec='seconds'),
        'passed': True,
        'production_results': 60,
        'stress_cases': 30,
        'independent_contact_matching_unchanged': True,
        'mass_error_max': max(q['mass_err'] for q in quality),
        'exchange_error_max': max(q['fm_err'] for q in quality),
        'linear_residual_max': max(q['max_lin_residual'] for q in quality),
        'boundary_ratio_max': max(q['boundary_D_over_dp'] for q in quality),
        'table_sha256': hashlib.sha256((TAB/'contrast_30.csv').read_bytes()).hexdigest(),
        'scope': 'Completed contrast-stage conservation and independent matching. Full source and field audit remains a final separate gate.'
    }
    (ROOT/'evidence/completed_contrast_audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
