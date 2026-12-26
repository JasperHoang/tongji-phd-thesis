"""Prepare immutable, independently checked restart inputs; no process mutation."""
from __future__ import annotations
import json
import shutil
import traceback
from datetime import datetime, timezone
from pathlib import Path
from recover_reboot_continuations import recover
from continuation_publication import read, write, sha
from volume_schedule import schedule_from_checkpoint

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'equal_volume_20261030'

def main() -> None:
    BASE.mkdir(exist_ok=True)
    archive=BASE/'original_120s'
    archive.mkdir(exist_ok=True)
    for name in ('summary.json','campaign.json','index.html','live_depth/manifest.json',
                 'verification/healthy_first_dispatcher.json','verification/cycle_v26_launches.json',
                 'verification/wet_v24_launches.json'):
        dest=archive/name
        if not dest.exists():
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(ROOT/name,dest)
    live=read(ROOT/'live_depth/manifest.json')
    jobs=[]; errors=[]
    for row in live['source_rows']:
        if row['qualified120']:continue
        identifier=row['case_id'];source=Path(row['source_run'])
        result=None
        for attempt in range(1,4):
            dest=BASE/'sources'/(identifier+f'_capture{attempt}')
            if dest.exists():
                if (dest/'ready_job.json').exists():
                    result=read(dest/'ready_job.json');break
                continue
            try:
                result=recover(identifier,source,dest)
                cfg=read(dest/'config.json');summary=read(dest/'results/summary.json')
                planned, final=schedule_from_checkpoint(cfg,summary['seed_time_s'],
                        summary['seed_time_s']+result['checkpoint_elapsed_s'])
                manifest=read(source/'continuation_manifest.json')
                result.update(original_run=str(source),original_pid=manifest.get('pid'),
                              max_dt_s=manifest.get('max_dt_s',.1),
                              switch_elapsed_s=planned['switch_elapsed_s'],
                              new_rate_m3_s=planned['continuation_rate_m3_s'],
                              target_added_volume_m3=3.6,
                              expected_final_elapsed_s=final-summary['seed_time_s'],
                              checkpoint_sha256=sha(dest/'capture/checkpoint.npz'),
                              checkpoint_schema_sha256=sha(dest/'capture/checkpoint_schema.json'))
                write(dest/'planned_target_config.json',planned)
                write(dest/'ready_job.json',result)
                print(json.dumps({'ready':identifier,'switch_s':result['switch_elapsed_s'],
                                 'new_rate_m3_min':result['new_rate_m3_s']*60,
                                 'final_s':result['expected_final_elapsed_s']},ensure_ascii=False),flush=True)
                break
            except Exception as error:
                result=None
                if attempt==3:
                    errors.append({'case_id':identifier,'source':str(source),'error':repr(error),
                                   'traceback':traceback.format_exc()})
                    print(json.dumps(errors[-1],ensure_ascii=False),flush=True)
        if result is not None:jobs.append(result)
        write(BASE/'prepared_jobs.json',{'generated_utc':datetime.now(timezone.utc).isoformat(),
             'jobs':jobs,'errors':errors,'preserved_completed120':[r['case_id'] for r in live['source_rows'] if r['qualified120']]})
    print(json.dumps({'ready_count':len(jobs),'errors':len(errors)},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
