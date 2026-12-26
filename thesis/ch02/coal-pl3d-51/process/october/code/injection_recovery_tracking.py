"""Read recovery registrations and the certified starting state for reporting."""
from pathlib import Path

import numpy as np

from continuation_publication import read, sha
from equal_volume_plot_core import decode, array_sha
from volume_schedule import pumped

RECOVERY_GROUPS = (34, 35, 36, 37, 38, 39, 40)


def recovery_groups(root: Path) -> tuple:
    """Reload the explicit reporting registry without touching solver processes."""
    registry = root / 'verification/recovery_reporting_groups.json'
    groups = read(registry)['groups'] if registry.exists() else list(RECOVERY_GROUPS)
    if not isinstance(groups, list) or any(type(n) is not int or not 34 <= n <= 999 for n in groups):
        raise ValueError('Invalid recovery reporting registry')
    return tuple(dict.fromkeys((*RECOVERY_GROUPS, *groups)))


def merge_formal(target: dict, rows: list) -> None:
    """Prefer the most recently created branch, never the largest model time."""
    def created(row):
        return float(row.get('created', row.get('create_time', 0)) or 0)
    for row in rows:
        old = target.get(row['case_id'])
        if old is None or created(row) >= created(old):
            target[row['case_id']] = row


def restored_prefix(run: Path, cfg: dict) -> tuple:
    """Before the first accepted new step, report the restored branch exactly."""
    manifest = read(run / 'continuation_manifest.json')
    prefix = read(run / 'prefix_certificate.json')
    checkpoint = Path(manifest['checkpoint'])
    schema = checkpoint.with_name(checkpoint.stem + '_schema.json')
    for path in (checkpoint, schema):
        assert sha(path) == manifest['sources_sha256'][str(path)]
    fr = decode(checkpoint)
    assert abs(float(fr.time) - manifest['checkpoint_time_s']) < 1.e-9
    assert abs(float(fr.time) - prefix['checkpoint_time_s']) < 1.e-9
    cert = prefix['exact_checkpoint_supply_certificate']
    assert cert['passed'] and abs(cert['time_s'] - fr.time) < 1.e-9
    for name, value in [('width', fr.w), ('fluid_pressure', fr.pFluid),
                        ('front', fr.Ffront), ('actual_leakoff', fr.LkOff)]:
        assert cert[name + '_sha256'] == array_sha(value)
    assert prefix['all_prefix_rows_pressure_and_global_mass_checked']
    added = pumped(cfg, float(fr.time), prefix['original_seed_time_s'])
    expected = prefix['original_seed_volume_m3'] + added
    stored = float(np.sum(fr.w) * fr.mesh.EltArea + np.sum(fr.LkOffTotal))
    assert abs(stored - expected) / expected <= 1.e-6
    assert np.min(fr.pFluid[np.asarray(fr.EltCrack, dtype=int)]) >= 0
    return (float(fr.time) - prefix['original_seed_time_s'], added,
            str(checkpoint), sha(checkpoint))
