"""Independent data/source checks for the plotting deliverable; no solver calls."""
from pathlib import Path
import csv, hashlib, json, sys
import numpy as np

sys.dont_write_bytecode = True
R = Path(__file__).resolve().parent
B = R.parent
sys.path.insert(0, str(B / 'runtime/core'))
from mesh_tools import load_mesh

def read(name):
    with (R / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def main():
    manifest = json.loads((R / 'data_manifest.json').read_text(encoding='utf-8'))
    coords = read('probe_coordinates.csv')
    paths = read('midpoint_paths.csv')
    summaries = read('midpoint_summary.csv')
    assert len(coords) == 96 and len(paths) == 576
    assert all(int(r['containing_cells']) == 1 for r in coords)
    lookup = {(r['case_id'], int(r['day']), r['probe']): r for r in paths}
    assert len(lookup) == len(paths)
    source_count = state_count = 0
    max_stress_error_pa = max_csv_error = max_eigen_error = 0.
    for c in manifest['cases']:
        case = c['case_id']; run = Path(c['source_run']); mesh_path = Path(c['mesh_path'])
        checkfiles = [(mesh_path, c['mesh_sha256']),
                      (run / 'reference.npz', c['reference_sha256']),
                      (run / 'settings.json', c['settings_sha256']),
                      (mesh_path.parent / 'material_fields.npz', c['material_sha256']),
                      (B / 'shmin_xy_zm30_20260911/wells' / f'{case}_fracture_intersections.csv', c['intersections_sha256'])]
        checkfiles += [(run / fn, h) for fn, h in c['source_state_sha256'].items()]
        for p, h in checkfiles:
            assert sha(p) == h, str(p)
            source_count += 1
        rows = sorted([r for r in coords if r['case_id'] == case], key=lambda r:r['probe'])
        cells = np.array([int(r['cell_id']) for r in rows])
        points = np.array([[float(r[k]) for k in ('x_m','y_m','z_m')] for r in rows])
        bary = np.array([[float(r[f'barycentric_{j}']) for j in range(4)] for r in rows])
        mesh = load_mesh(str(mesh_path))
        nodes = mesh.nodes_mech[mesh.tet_to_node_mech[cells]]
        np.testing.assert_allclose(np.einsum('ij,ijk->ik', bary, nodes), points, atol=1e-10, rtol=0)
        np.testing.assert_allclose(points[:, 2], -30., atol=1e-12, rtol=0)
        with np.load(mesh_path.parent / 'material_fields.npz') as z:
            E = z['E_Pa'][cells]; nu = z['nu'][cells]; alpha = z['biot_alpha'][cells]
        mu = E / (2 * (1 + nu)); lam = E * nu / ((1 + nu) * (1 - 2 * nu))
        for day in manifest['days']:
            with np.load(run / f'state_day_{day:03d}.npz') as z:
                assert float(z['t']) == day * 86400.
                u = z['u'].reshape(-1,3)[mesh.tet_to_node_mech[cells]]
                grad = np.linalg.solve(nodes[:,1:] - nodes[:,:1], u[:,1:] - u[:,:1])
                strain = (grad + grad.transpose(0,2,1)) / 2
                tension = 2 * mu[:,None,None] * strain
                tension += ((lam * np.trace(strain,axis1=1,axis2=2) - alpha * z['p'][cells])[:,None,None] * np.eye(3))
                recovered = -tension[:,[0,1,2,0,1,0],[0,1,2,1,2,2]]
                saved = z['total_stress_compression_Pa'][cells]
                err = float(abs(recovered - saved).max()); max_stress_error_pa = max(max_stress_error_pa, err)
                np.testing.assert_allclose(recovered, saved, atol=1e-4, rtol=1e-10)
                eig = np.linalg.eigvalsh(saved[:,[0,3,3,1]].reshape(-1,2,2)) / 1e6
                max_eigen_error = max(max_eigen_error, float(abs(eig[:,0] - z['Shmin_Pa'][cells]/1e6).max()))
                for i, row in enumerate(rows):
                    out = lookup[(case, day, row['probe'])]
                    pairs = {'Shmin_MPa':z['Shmin_Pa'][cells[i]]/1e6, 'SHmax_MPa':z['SHmax_Pa'][cells[i]]/1e6,
                             'p_MPa':z['p'][cells[i]]/1e6, 'effective_Shmin_MPa':eig[i,0]-alpha[i]*z['p'][cells[i]]/1e6}
                    pairs.update({f'sigma_{n}_MPa':saved[i,j]/1e6 for j,n in enumerate(['xx','yy','zz','xy'])})
                    for name, val in pairs.items():
                        e = abs(float(out[name]) - val); max_csv_error = max(max_csv_error,e)
                        assert e < 2e-12, (case, day, row['probe'], name, e)
            state_count += 1
        print(f'{case}: source hashes, midpoint coordinates and six stress histories verified', flush=True)
    tcrit = 3.182446305284263
    max_interval_error = 0.
    for r in summaries:
        group = [lookup[(r['case_id'],int(r['day']),f'P{i}')][r['field']] for i in range(1,5)]
        v = np.array(group, float); mean = sum(v) / 4
        sd = np.sqrt(sum((v - mean)**2) / 3)
        expected = {'mean':mean, 'sample_sd':sd, 'se':sd/2,
                    'ci95_low':mean-tcrit*sd/2, 'ci95_high':mean+tcrit*sd/2, 'ci95_width':tcrit*sd}
        assert int(r['n']) == 4
        for k, val in expected.items():
            e = abs(float(r[k])-val); max_interval_error = max(max_interval_error,e)
            assert e < 1e-10, (r['case_id'],r['day'],r['field'],k,e)
    bounds = {}
    for field, limits in [('Shmin_MPa',(24,40)), ('delta_Shmin_MPa',(-4.35,.2))]:
        selected = [r for r in summaries if r['field'] == field]
        lo = min(float(r['ci95_low']) for r in selected); hi = max(float(r['ci95_high']) for r in selected)
        assert limits[0] <= lo <= hi <= limits[1], (field,lo,hi,limits)
        bounds[field] = {'data_and_ci_range':[lo,hi], 'axis_range':limits, 'not_clipped':True}
    prior = json.loads((R/'closure_verification.json').read_text(encoding='utf-8'))
    assert prior['passed'] and len(prior['cases']) == 24
    from PIL import Image
    import xml.etree.ElementTree as ET
    figures = json.loads((R/'figure_manifest.json').read_text(encoding='utf-8'))['figures']
    assert len(figures) == 12
    for f in figures:
        with Image.open(f['png']) as im:
            assert min(im.size) >= 1600
            im.verify()
        ET.parse(f['svg'])
    output = dict(passed=True, cases=24, probes=96, point_time_samples=576, source_files_unchanged=source_count,
                  states_rechecked=state_count, independent_stress_max_error_Pa=max_stress_error_pa,
                  csv_roundtrip_max_error_MPa=max_csv_error, horizontal_eigen_max_error_MPa=max_eigen_error,
                  summary_rows_verified=len(summaries), maximum_ci_recalculation_error=max_interval_error,
                  axis_bounds=bounds, fracture_aperture_replay_max_error_m=max(r['maximum_reconstructed_aperture_error_m'] for r in prior['cases']),
                  png_count=12, svg_count=12, new_production_solves=0)
    (R/'delivery_verification.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
    print(json.dumps(output,indent=2))

if __name__ == '__main__':
    main()
