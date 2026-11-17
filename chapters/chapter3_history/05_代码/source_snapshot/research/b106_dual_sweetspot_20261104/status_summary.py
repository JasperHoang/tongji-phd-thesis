"""Read-only compact status for the ongoing numerical work."""
import csv
import datetime
import json
import time
import psutil
from pathlib import Path

root=Path(__file__).resolve().parent
queue=json.loads((root/'outputs/queue_status.json').read_text('utf-8'))
post=json.loads((root/'outputs/postprocess/status.json').read_text('utf-8'))
age=time.time()-(root/'outputs/queue_status.json').stat().st_mtime
queue_active=psutil.pid_exists(queue['pid'])
post_active=psutil.pid_exists(post['pid'])
health_issue=(queue['completed']<queue['total'] and (not queue_active or age>120)) or (
    len(post['completed_stages'])<len(post['required']) and not post_active)
with (root/'outputs/batch134_G1/runs_summary.csv').open(encoding='utf-8-sig',newline='') as f:
    main_count=len(list(csv.DictReader(f)))
print(json.dumps({'time':datetime.datetime.now().isoformat(timespec='seconds'),
    'done':queue['completed'],'total':queue['total'],'main':main_count,
    # A worker can finish after the manager's start-of-cycle completed snapshot.
    # Recheck its durable completion record before reporting a failure.
    'failed':[jid for jid in queue['failed_this_run'] if not (root/'outputs/jobs'/jid/'row.json').exists()],
    'stage_failures':[p.name for p in (root/'outputs/postprocess').glob('*.failure.json')],
    'queue_age_s':round(age,1),'queue_alive':queue_active,'postprocessor_alive':post_active,
    'health_issue':health_issue,
    'native':(root/'evidence/native_contact_85_early.json').exists(),
    'stages':post['completed_stages']},ensure_ascii=False))
