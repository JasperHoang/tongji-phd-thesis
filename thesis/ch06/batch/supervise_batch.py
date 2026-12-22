"""Keep the existing local batch controller alive without replacing active jobs."""
import os
from pathlib import Path
import subprocess
import time
import psutil
from batch_manager import BATCH, now, read_json, dump, spawn


def main():
    own=read_json(BATCH/'supervisor.json')
    if own.get('pid') and psutil.pid_exists(own['pid']):
        raise RuntimeError('A batch supervisor already exists.')
    manifest=read_json(BATCH/'batch_manifest.json')
    restarted=[]
    while True:
        state=read_json(BATCH/'batch_status.json')
        if not state:
            raise RuntimeError('Batch state unavailable; refusing to guess job ownership.')
        status=state.get('status')
        own=dict(pid=os.getpid(),updated_utc=now(),status='monitoring',
                 manager_pid=state.get('manager_pid'),controller_restarts=restarted)
        if status in ('completed','completed_with_failures','paused'):
            own['status']=status
            dump(BATCH/'supervisor.json',own)
            print(f'Batch ended: {status}; {state.get("counts")}',flush=True)
            return 0 if status=='completed' else 2
        manager=None
        try:
            manager=psutil.Process(state['manager_pid'])
            command=manager.cmdline()
            if not any(str(BATCH).lower() in part.lower() and 'batch_manager' in part.lower() for part in command):
                raise RuntimeError('Recorded manager PID belongs to another process.')
            if not manager.is_running() or manager.status()==psutil.STATUS_ZOMBIE:
                manager=None
        except psutil.NoSuchProcess:
            manager=None
        if manager is None:
            if len(restarted)>=3:
                own.update(status='attention_required',error='Controller stopped three times; active case outputs preserved.')
                dump(BATCH/'supervisor.json',own)
                raise RuntimeError(own['error'])
            command=[manifest['python'],'-B','-u',str(BATCH/'batch_manager_resumable.py'),
                     '--max-workers',str(state.get('max_workers',6))]
            child=spawn(command,BATCH/f'manager_recovery_{len(restarted)+1:02d}.log')
            restarted.append(dict(pid=child.pid,utc=now()))
            print(f'Restarted controller PID {child.pid}; it will attach to existing jobs.',flush=True)
            # Give the replacement time to publish its PID before reading again.
        dump(BATCH/'supervisor.json',own)
        time.sleep(20)


if __name__=='__main__':
    raise SystemExit(main())
