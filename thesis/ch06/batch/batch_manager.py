"""Run the 24 frozen V6 cases, preserving accepted states and verifying outputs."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

import psutil

BATCH = Path(__file__).resolve().parent
NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (FileNotFoundError, json.JSONDecodeError, PermissionError):
        return {}


def dump(path: Path, data: dict) -> None:
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def spawn(command: list[str], log: Path) -> subprocess.Popen:
    env = os.environ.copy()
    env.update(PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8',
               MKL_NUM_THREADS='4', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('ab', buffering=0) as stream:
        return subprocess.Popen(command, cwd=BATCH, stdout=stream, stderr=subprocess.STDOUT,
                                env=env, creationflags=NO_WINDOW)


def write_status(state: dict) -> None:
    state['updated_utc'] = now()
    state['free_memory_GiB'] = psutil.virtual_memory().available / 1024**3
    state['counts'] = {name: sum(c['status'] == name for c in state['cases'])
                       for name in ('queued', 'running', 'verifying', 'verified', 'failed', 'verification_failed', 'paused')}
    dump(BATCH / 'batch_status.json', state)
    lines = ['# V6 sensitivity production status', '',
             f"Updated UTC: {state['updated_utc']}", '',
             'Target: 365 production days for all 24 cases. A case is complete only after saved-state verification passes.', '',
             f"Overall: {state['status']}. Verified: {state['counts']['verified']}/24. "
             f"Running: {state['counts']['running']}. Verifying: {state['counts']['verifying']}. "
             f"Queued: {state['counts']['queued']}. Failed: {state['counts']['failed'] + state['counts']['verification_failed']}.", '',
             '| Case | Status | Accepted day | Step | Elapsed / min | Details |',
             '|---|---|---:|---:|---:|---|']
    for case in state['cases']:
        seconds = case.get('elapsed_seconds', 0)
        details = case.get('error', '').replace('|', '/').replace('\n', ' ')[:200]
        lines.append(f"| {case['case_id']} | {case['status']} | {case.get('accepted_day', 0):g} | "
                     f"{case.get('accepted_steps', 0)} | {seconds/60:.1f} | {details} |")
    lines += ['', 'Exact parameters: [physical_parameters.md](physical_parameters.md).',
              'Inputs and source provenance: [batch_manifest.json](batch_manifest.json).',
              'Per-case checkpoints, logs, summary and verification live under `cases/<case_id>/attempt_01/`.',
              'Create a file named `STOP` in this batch directory to pause after accepted steps; existing outputs are preserved.', '']
    temporary = BATCH / 'batch_status.md.tmp'
    temporary.write_text('\n'.join(lines), encoding='utf-8')
    temporary.replace(BATCH / 'batch_status.md')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-workers', type=int, default=3)
    options = parser.parse_args()
    if not 1 <= options.max_workers <= 4:
        raise ValueError('Use one to four case processes.')
    if (BATCH / 'batch_status.json').exists():
        raise FileExistsError('Batch status already exists; inspect it before starting another manager.')
    manifest = read_json(BATCH / 'batch_manifest.json')
    assert len(manifest['cases']) == 24 and manifest['end_day'] == 365
    assert (BATCH / 'physical_parameters.md').exists()
    interpreter = manifest['python']
    runtime = BATCH / 'runtime'
    ordered = sorted(manifest['cases'], key=lambda c: (c['case_id'] != 'ds_p00_a000', -c['n_tetrahedra']))
    state = {'status': 'running', 'started_utc': now(), 'manager_pid': os.getpid(),
             'end_day': 365, 'max_workers': options.max_workers, 'threads_per_case': 4,
             'pilot_case': 'ds_p00_a000', 'pilot_verification': 'pending',
             'cases': [{'case_id':c['case_id'], 'status':'queued',
                        'contrast_MPa':c['contrast_MPa'], 'angle_deg':c['angle_deg'],
                        'frozen_directory':c['frozen_directory'], 'accepted_day':0.0, 'accepted_steps':0}
                       for c in ordered]}
    active: dict[str, subprocess.Popen] = {}
    pilot_verifier = None
    pilot_started = False
    stop_requested = False
    write_status(state)
    print(f'Batch manager PID {os.getpid()}; 24 cases; target 365 days', flush=True)

    while True:
        if (BATCH / 'STOP').exists():
            stop_requested = True
        for case in state['cases']:
            ident = case['case_id']
            if ident not in active:
                continue
            output = Path(case['output_directory'])
            progress = read_json(output / 'progress.json')
            if progress:
                case.update(accepted_day=progress['day'], accepted_steps=progress['steps'],
                            elapsed_seconds=progress['elapsed_seconds'],
                            last_step=progress['last_step'])
            try:
                case['working_set_GiB'] = psutil.Process(active[ident].pid).memory_info().rss / 1024**3
            except psutil.Error:
                pass
            if stop_requested and case['status'] == 'running' and output.exists():
                (output / 'STOP').touch()
            code = active[ident].poll()
            if code is None:
                continue
            del active[ident]
            if case['status'] == 'running':
                summary = read_json(output / 'summary.json')
                if code == 0 and summary.get('completed') and summary.get('accepted_time_days') == 365:
                    case.update(status='verifying', production_summary=summary, accepted_day=365.0,
                                accepted_steps=summary['accepted_steps'], elapsed_seconds=summary['elapsed_seconds'])
                    command = [interpreter, '-B', '-u', str(runtime / 'verify_run.py'), '--run', str(output)]
                    active[ident] = spawn(command, output / 'verification.log')
                    case['pid'] = active[ident].pid
                    print(f'PRODUCTION COMPLETE {ident}; verifying saved states', flush=True)
                else:
                    failure = read_json(output / 'failure.json')
                    case.update(status='paused' if stop_requested else 'failed', exit_code=code,
                                error=failure.get('error', f'Production process exit code {code}; see production.log'))
                    print(f"{case['status'].upper()} {ident}: {case['error']}", flush=True)
            else:
                verification = read_json(output / 'readback_verification.json')
                if code == 0 and verification.get('passed') and not verification.get('partial'):
                    case.update(status='verified', completed_utc=now(), verification_file=str(output / 'readback_verification.json'))
                    print(f'VERIFIED {ident}', flush=True)
                else:
                    case.update(status='verification_failed', exit_code=code, error='Saved-state verification failed; see verification.log')
                    print(f'VERIFICATION FAILED {ident}', flush=True)

        pilot = state['cases'][0]
        if pilot_started and not stop_requested and state['pilot_verification'] == 'pending':
            output = Path(pilot['output_directory'])
            if (output / 'state_day_002.npz').exists() and pilot_verifier is None:
                command = [interpreter, '-B', '-u', str(runtime / 'verify_run.py'), '--run', str(output),
                           '--days', '0', '2', '--partial', '--report', str(BATCH / 'pilot_verification.json')]
                pilot_verifier = spawn(command, BATCH / 'pilot_verification.log')
                state['pilot_verifier_pid'] = pilot_verifier.pid
                print('Pilot accepted day 2; checking original saved physics before releasing the queue', flush=True)
            if pilot_verifier is not None and pilot_verifier.poll() is not None:
                result = read_json(BATCH / 'pilot_verification.json')
                if pilot_verifier.returncode == 0 and result.get('passed'):
                    state['pilot_verification'] = 'passed'
                    print('PILOT VERIFICATION PASSED; remaining cases may run', flush=True)
                else:
                    state['pilot_verification'] = 'failed'
                    stop_requested = True
                    state['error'] = 'Pilot saved-state verification failed. Queue paused; inspect pilot_verification.log.'
            elif pilot['status'] in ('failed', 'verification_failed', 'paused'):
                stop_requested = True
                state['error'] = 'Pilot production failed before queue release; investigate the saved failure.'

        limit = options.max_workers if state['pilot_verification'] == 'passed' else 1
        while not stop_requested and len(active) < limit:
            queued = next((c for c in state['cases'] if c['status'] == 'queued'), None)
            if queued is None:
                break
            # Retain headroom for the user's applications and sparse-factor peaks.
            if active and psutil.virtual_memory().available / 1024**3 < 22:
                state['resource_note'] = 'Waiting for at least 22 GiB available before starting another case.'
                break
            output = BATCH / 'cases' / queued['case_id'] / 'attempt_01'
            output.parent.mkdir(parents=True, exist_ok=True)
            assert not output.exists(), str(output)
            config = Path(queued['frozen_directory']) / 'config/layers.json'
            command = [interpreter, '-B', '-u', str(runtime / 'compute_predicted.py'), '--config', str(config),
                       '--out', str(output), '--end-day', '365', '--reuse-correction',
                       '--masked-anderson', '--anderson-depth', '4']
            process = spawn(command, output.parent / 'production.log')
            active[queued['case_id']] = process
            queued.update(status='running', output_directory=str(output), pid=process.pid,
                          started_utc=now(), command=command, production_log=str(output.parent / 'production.log'))
            pilot_started = True
            print(f"START {queued['case_id']} PID={process.pid}", flush=True)

        if stop_requested:
            state['status'] = 'stopping' if active else 'paused'
        elif not active and not any(c['status'] == 'queued' for c in state['cases']):
            state['status'] = 'completed' if all(c['status'] == 'verified' for c in state['cases']) else 'completed_with_failures'
        write_status(state)
        if state['status'] in ('paused', 'completed', 'completed_with_failures'):
            if pilot_verifier is not None and pilot_verifier.poll() is None:
                pilot_verifier.wait()
            print(f"BATCH {state['status'].upper()}: {state['counts']}", flush=True)
            return 0 if state['status'] == 'completed' else 2
        time.sleep(15)


if __name__ == '__main__':
    raise SystemExit(main())
