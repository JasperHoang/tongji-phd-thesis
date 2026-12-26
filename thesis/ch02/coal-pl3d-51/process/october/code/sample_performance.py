"""Read-only host resource sample for the current scientific batch."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import psutil

ROOT = Path(__file__).resolve().parents[1]


def option(command, flag):
    return command[command.index(flag) + 1] if flag in command and command.index(flag) + 1 < len(command) else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seconds', type=float, default=15.)
    parser.add_argument('--label', default='after_parallel16')
    args = parser.parse_args()
    if not 1 <= args.seconds <= 45 or not args.label.replace('_', '').isalnum():
        parser.error('Invalid sample duration or report label')
    processes = []
    for process in psutil.process_iter(['pid', 'ppid', 'name', 'cmdline']):
        try:
            if ROOT.name in ' '.join(process.info['cmdline'] or []) and 'python' in (process.info['name'] or '').lower():
                process.cpu_percent(None)
                processes.append(process)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    psutil.cpu_percent(None, percpu=True)
    io_before = psutil.disk_io_counters()
    started = time.monotonic()
    time.sleep(args.seconds)
    elapsed = time.monotonic() - started
    cpu = psutil.cpu_percent(None, percpu=True)
    memory, io_after = psutil.virtual_memory(), psutil.disk_io_counters()
    rows, runs, runners = [], set(), set()
    for process in processes:
        try:
            command = process.cmdline()
            child_run = option(command, '--child-directory')
            wrapper_run = option(command, '--output') if any(Path(a).name.startswith('solve_') and a.endswith('.py') for a in command) else None
            run = child_run or wrapper_run
            if run:
                runs.add(str(Path(run).resolve()).casefold())
            if child_run:
                runners.add(str(Path(child_run).resolve()).casefold())
            rows.append({'pid': process.pid, 'command': command, 'status': process.status(),
                         'cpu_percent_one_core': process.cpu_percent(None),
                         'rss_gb': process.memory_info().rss / 2**30,
                         'role': 'PDE' if child_run else 'adapter' if wrapper_run else 'other'})
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    result = {'utc': datetime.now(timezone.utc).isoformat(), 'sample_seconds': elapsed,
              'cpu_physical': psutil.cpu_count(logical=False), 'cpu_logical': psutil.cpu_count(),
              'cpu_total_percent': sum(cpu) / len(cpu), 'memory_available_gb': memory.available / 2**30,
              'actual_unique_run_count': len(runs), 'actual_PDE_runner_count': len(runners),
              'preparing_run_count': len(runs - runners),
              'disk_write_mb_s': (io_after.write_bytes - io_before.write_bytes) / 2**20 / elapsed,
              'disk_read_mb_s': (io_after.read_bytes - io_before.read_bytes) / 2**20 / elapsed,
              'workspace_PDE_cpu_core_equivalents': sum(x['cpu_percent_one_core'] for x in rows if x['role'] == 'PDE') / 100,
              'processes': rows}
    target = ROOT / f'verification/performance_resources_{args.label}.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(target)
    print(json.dumps({k: v for k, v in result.items() if k != 'processes'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
