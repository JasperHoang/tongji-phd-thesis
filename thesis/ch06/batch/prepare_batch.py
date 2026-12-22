"""Freeze the reviewed V6 inputs and adapt its validated checkpoint driver."""
from __future__ import annotations
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

BATCH = Path(__file__).resolve().parent
SENSITIVITY = BATCH.parent
PROJECT = SENSITIVITY.parent
PREVIOUS = PROJECT / 'results/v5_v6_shmin_comparison_20260909'


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_once(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


def main() -> None:
    manifest_path = BATCH / 'batch_manifest.json'
    if manifest_path.exists():
        raise FileExistsError('The batch is already frozen; do not overwrite its provenance.')
    baseline = json.loads((SENSITIVITY / 'baseline/v6_source_manifest.json').read_text(encoding='utf-8'))
    runtime = BATCH / 'runtime'
    core = runtime / 'core'
    core.mkdir(parents=True, exist_ok=True)
    for name, sha in baseline['sources'].items():
        assert digest(PROJECT / name) == sha, name
        shutil.copy2(PROJECT / name, core / name)
        assert digest(core / name) == sha
    original_helpers = {}
    for name in ('compute.py', 'compute_predicted.py', 'linear_acceleration.py', 'predictive_guess.py', 'verify_run.py'):
        original_helpers[name] = digest(PREVIOUS / name)
        shutil.copy2(PREVIOUS / name, runtime / name)

    path = runtime / 'compute.py'
    source = path.read_text(encoding='utf-8')
    source = replace_once(source, 'ROOT = HERE.parents[1]', "ROOT = HERE / 'core'")
    source = replace_once(source, "p.add_argument('--out', type=Path, required=True)",
                          "p.add_argument('--out', type=Path, required=True)\n    p.add_argument('--config', type=Path, required=True)")
    source = replace_once(source, "cfg = LayerConfig.from_json(ROOT/'config/layers.json')", "cfg = LayerConfig.from_json(opts.config)")
    source = replace_once(source, "config=json.loads((ROOT/'config/layers.json').read_text(encoding='utf-8')),",
                          "config=json.loads(opts.config.read_text(encoding='utf-8')),\n                    config_source=str(opts.config.resolve()),\n                    config_sha256=hashlib.sha256(opts.config.read_bytes()).hexdigest(),")
    source = replace_once(source, '(30., 90., 180., 365.)', '(2., 30., 90., 180., 365.)')
    source = replace_once(source, "dump(out/'summary.json', summary)",
                          "summary['geostatic_residual'] = sim.initial_geostatic_residual\n        summary['initial_total_mass_kg_water_oil'] = sim.initial_mass.tolist()\n        summary['final_total_mass_kg_water_oil'] = inv.tolist()\n        dump(out/'summary.json', summary)")
    path.write_text(source, encoding='utf-8')

    path = runtime / 'verify_run.py'
    source = path.read_text(encoding='utf-8')
    source = replace_once(source, "p.add_argument('--partial', action='store_true')",
                          "p.add_argument('--partial', action='store_true')\n    p.add_argument('--report', type=Path)")
    source = replace_once(source, "provenance = json.loads((HERE/'source_provenance.json').read_text(encoding='utf-8'))",
                          "config_path = Path(settings['config_source'])\n    cfg = driver.LayerConfig.from_json(config_path)")
    source = replace_once(source, "assert hashlib.sha256((driver.ROOT/'data/mesh_v6.npz').read_bytes()).hexdigest() == settings['mesh_sha256']",
                          "assert hashlib.sha256(cfg.resolve_mesh_path().read_bytes()).hexdigest() == settings['mesh_sha256']")
    source = replace_once(source, "assert json.loads((driver.ROOT/'config/layers.json').read_text(encoding='utf-8')) == settings['config']",
                          "assert json.loads(config_path.read_text(encoding='utf-8')) == settings['config']\n    assert hashlib.sha256(config_path.read_bytes()).hexdigest() == settings['config_sha256']")
    source = replace_once(source, "    for group in ('original_input_sha256', 'original_v5_source_sha256'):\n        for path, sha in provenance[group].items():\n            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha, path\n", '')
    source = replace_once(source, "sim = driver.build_model(driver.LayerConfig.from_json(driver.ROOT/'config/layers.json'),\n                            driver.load_mesh(driver.ROOT/'data/mesh_v6.npz'),driver.parse_args([]))",
                          "sim = driver.build_model(cfg, driver.load_mesh(cfg.resolve_mesh_path()),driver.parse_args([]))")
    source = replace_once(source, 'v5_sources_and_results_unchanged=True, v6_core_sources_unchanged=True',
                          'frozen_inputs_unchanged=True, frozen_v6_core_sources_unchanged=True')
    source = replace_once(source, "saved_stress,saved_shmin = z['total_stress_compression_Pa'],z['Shmin_Pa']",
                          "saved_stress,saved_shmin = z['total_stress_compression_Pa'],z['Shmin_Pa']\n            saved_shmax = z['SHmax_Pa']")
    source = replace_once(source, 'minimum = np.linalg.eigvalsh(horizontal)[:,0]',
                          "eigenvalues = np.linalg.eigvalsh(horizontal)\n        minimum = eigenvalues[:,0]\n        np.testing.assert_allclose(eigenvalues[:,1],saved_shmax,rtol=1e-10,atol=1e-4)")
    source = replace_once(source, "driver.dump(HERE/f'readback_verification{suffix}.json',result)",
                          "driver.dump(args.report or args.run/f'readback_verification{suffix}.json',result)")
    path.write_text(source, encoding='utf-8')

    cases = []
    reference_global = None
    for config_path in sorted((SENSITIVITY / 'models').glob('*/config/layers.json')):
        original = config_path.parents[1]
        config = json.loads(config_path.read_text(encoding='utf-8'))
        ident = config['_sensitivity']
        diff, angle = ident['stress_difference_MPa'], ident['angle_deg']
        assert ident['physical_fractures'] == 5
        assert config['layers'][1]['stress']['sigma_h_MPa'] == 35
        assert config['layers'][1]['stress']['sigma_H_MPa'] == 40
        for i in (0, 2):
            assert config['layers'][i]['stress']['sigma_h_MPa'] == 35 + diff
            assert config['layers'][i]['stress']['sigma_H_MPa'] == 40 + diff
        assert all(layer['stress']['sigma_V_MPa'] == 45 for layer in config['layers'])
        assert config['bc']['top']['value_MPa'] == -45
        assert config['global']['fluid']['p_0_MPa'] == 20
        if reference_global is None:
            reference_global = config['global']
        assert config['global'] == reference_global
        audit = json.loads((original / 'review/independent_validation.json').read_text(encoding='utf-8'))
        assert audit['mesh_preflight_passed'] and audit['independent_input_checks_passed']
        artifacts = json.loads((original / 'artifact_manifest.json').read_text(encoding='utf-8'))['files']
        frozen = BATCH / 'inputs' / ident['case_id']
        hashes = {}
        for relative in ('config/layers.json', 'data/mesh_v6.npz', 'data/material_fields.npz', 'data/aperture_mapping.npz'):
            src = original / relative
            sha = digest(src)
            assert sha == artifacts[relative]['sha256'], str(src)
            target = frozen / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target)
            assert digest(target) == sha
            hashes[relative] = sha
        cases.append({'case_id': ident['case_id'], 'contrast_MPa': diff, 'angle_deg': angle,
                      'original_directory': str(original), 'frozen_directory': str(frozen),
                      'source_sha256': hashes, 'n_tetrahedra': audit['n_tetrahedra'],
                      'n_fracture_triangles': audit['n_fracture_triangles'],
                      'initial_aperture_mean_mm': audit['area_weighted_initial_aperture_mm'],
                      'initial_aperture_min_mm': audit['initial_aperture_min_mm'],
                      'initial_aperture_max_mm': audit['initial_aperture_max_mm']})
    assert len(cases) == 24
    assert {(c['contrast_MPa'], c['angle_deg']) for c in cases} == {(d,a) for d in (-5,0,5,10) for a in (0,15,30,45,60,75)}
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(),
                'model_revision': 'v5_fracture_restore_20260909', 'python': 'C:/Python314/python.exe',
                'end_day': 365, 'dt_days': 2, 'checkpoint_days': [0,2,30,90,180,365],
                'time_override': 'User selected 365 days; --end-day overrides the unchanged source config 20-day default.',
                'mass_tolerance': 1e-10, 'mechanics_tolerance': 1e-9, 'nonlinear_tolerance': 1e-8,
                'max_iter': 100, 'max_cutbacks': 12, 'threads_per_case': 4,
                'acceleration': 'Previously validated cached linear correction, masked Anderson depth 4 and initial-iterate predictor; physical equations and acceptance tolerances unchanged.',
                'core_sha256': baseline['sources'], 'original_helper_sha256': original_helpers,
                'runtime_helper_sha256': {p.name:digest(p) for p in runtime.glob('*.py')}, 'cases': cases}
    for path in runtime.rglob('*.py'):
        compile(path.read_text(encoding='utf-8'), str(path), 'exec')
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'cases':len(cases), 'source_files':len(baseline['sources']),
                      'frozen_input_checks':4*len(cases), 'compile_checks_passed':True,
                      'end_day':365, 'production_started':False}, indent=2))


if __name__ == '__main__':
    main()
