"""Freeze the user-requested 120-second revision without rewriting old inputs."""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic(path, value):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def main():
    campaign_path = ROOT / 'campaign.json'
    old = json.loads(campaign_path.read_text(encoding='utf-8'))
    if old['metadata'].get('target_injection_duration_s') == 120:
        print('Already migrated; immutable120 configs not rewritten.')
        return
    if old['metadata'].get('target_injection_duration_s') != 180:
        raise RuntimeError('Unexpected prior duration; inspect before migration')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    archive = ROOT / 'archive_duration180' / stamp
    archive.mkdir(parents=True, exist_ok=False)
    for name in ('campaign.json', 'summary.json', 'summary.csv', 'index.html', 'site_build_verification.json'):
        source = ROOT / name
        if source.exists():
            shutil.copy2(source, archive / name)
    shutil.copy2(ROOT / 'verification/pipeline_status.json', archive / 'pipeline_status.json')
    target = deepcopy(old)
    meta = target['metadata']
    seed = float(meta['seed_time_s'])
    final = seed + 120.
    meta.update(target_time_s=120., target_injection_duration_s=120.,
                nominal_injected_volume_m3=3.6, solver_target_time_s=final,
                duration_revision='user_requested_120s', duration_revision_utc=datetime.now(timezone.utc).isoformat(),
                prior_duration_s=180., prior_duration_archive=archive.relative_to(ROOT).as_posix(),
                depth_sweep_gif='depth_sweep/Coal_150m_3m_120s_Layered_Depth.gif',
                composite_render_metadata='composite_figure/outputs/render_metadata.json',
                composite_figure={ext: f'composite_figure/outputs/煤层51位置_非均质应力_缝长缝高综合图.{ext}'
                                  for ext in ('png', 'pdf', 'svg')})
    meta.pop('pipeline_selection_updated_utc', None)
    meta['assumptions'] = [text.replace('注液180s，新增5.4m³', '注液120s，新增3.6m³')
                           for text in meta['assumptions']]
    meta['assumptions'].append('用户已将最终注液时长由180s改为120s；旧目录名仅为历史路径，旧配置和原始结果保留。')
    folder = ROOT / 'configs_heterogeneous_q030_t120'
    folder.mkdir(exist_ok=True)
    records = []
    for entry in target['cases']:
        source_config = ROOT / entry['config']
        config = json.loads(source_config.read_text(encoding='utf-8'))
        changed = deepcopy(config)
        changed['final_time_s'] = final
        changed['snapshot_times_s'] = [t for t in config['snapshot_times_s'] if t <= final + 1e-8]
        if not any(abs(t - final) < 1e-8 for t in changed['snapshot_times_s']):
            changed['snapshot_times_s'].append(final)
        changed['snapshot_times_s'].sort()
        config_rel = f'configs_heterogeneous_q030_t120/{entry["case_id"]}.json'
        config_path = ROOT / config_rel
        if config_path.exists():
            raise FileExistsError(config_path)
        atomic(config_path, changed)
        if {k: v for k, v in changed.items() if k not in {'final_time_s', 'snapshot_times_s'}} != {
                k: v for k, v in config.items() if k not in {'final_time_s', 'snapshot_times_s'}}:
            raise RuntimeError('Physical inputs changed unexpectedly')
        old_run = entry['run_directory']
        entry.update(config=config_rel, target_time_s=120., target_injection_duration_s=120.,
                     solver_target_time_s=final, nominal_injected_volume_m3=3.6,
                     nominal_target_volume_m3=3.6, result_time_cap_s=final,
                     legacy_180_config=source_config.relative_to(ROOT).as_posix(),
                     legacy_180_run_directory=old_run,
                     preferred_120_run_directory=f'runs_heterogeneous_q030_t120/{entry["case_id"]}',
                     source_run_config=f'{old_run}/config.json',
                     target_revision='user_requested_120s')
        if entry['case_id'] == 'z2100':
            entry['terminal_snapshot_audit'] = 'terminal_snapshot_audits/z2100/audit.json'
        records.append({'case_id': entry['case_id'], 'old_config': source_config.relative_to(ROOT).as_posix(),
                        'old_config_sha256': sha(source_config), 'new_config': config_rel,
                        'new_config_sha256': sha(config_path), 'changed_keys': ['final_time_s', 'snapshot_times_s']})
    atomic(ROOT / 'campaign_120s.json', target)
    atomic(campaign_path, target)
    atomic(ROOT / 'verification/duration120_input_migration.json',
           {'passed': True, 'archive': archive.relative_to(ROOT).as_posix(), 'case_count': 51,
            'new_injection_duration_s': 120., 'new_injected_volume_m3': 3.6,
            'physical_parameters_changed': False, 'original_inputs_rewritten': False, 'configs': records})
    print(json.dumps({'duration_s': 120, 'volume_m3': 3.6, 'case_count': 51,
                      'archive': archive.relative_to(ROOT).as_posix()}))


if __name__ == '__main__':
    main()
