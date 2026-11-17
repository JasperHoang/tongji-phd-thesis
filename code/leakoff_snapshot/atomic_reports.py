"""Bounded Windows-safe publication of reports; never silently lose a result.

Diagnostic progress can remain stale after repeated share-lock failures. A
unique error record and retained intended payload expose that condition. Critical
results raise after bounded retries and must not be reported as complete.
"""
from pathlib import Path
from datetime import datetime
import csv, hashlib, io, json, os, sys, time, uuid

class AtomicReportError(OSError):
    pass

def atomic_text(path, text, *, critical=True, encoding='utf-8', max_attempts=10,
                retry_delay_s=.02, replace_fn=None, sleep_fn=None):
    path=Path(path)
    if max_attempts<1:raise ValueError('max_attempts must be positive')
    replace_fn=os.replace if replace_fn is None else replace_fn
    sleep_fn=time.sleep if sleep_fn is None else sleep_fn
    temporary=path.parent/('.ar-'+uuid.uuid4().hex[:12]+'.tmp')
    attempts=0
    try:
        path.parent.mkdir(parents=True,exist_ok=True)
        with temporary.open('x',encoding=encoding,newline='') as stream:
            stream.write(text);stream.flush()
            if critical:os.fsync(stream.fileno())
        while attempts<max_attempts:
            attempts+=1
            try:
                replace_fn(temporary,path)
                return {'updated':True,'attempts':attempts,'path':str(path),'failure_record':None}
            except PermissionError:
                if attempts>=max_attempts:raise
                sleep_fn(min(retry_delay_s*2**(attempts-1),.25))
    except OSError as error:
        stamp=datetime.now().astimezone().isoformat()
        record={'created_local':stamp,'target':str(path),'updated':False,'critical':critical,
                'attempts':attempts,'error_type':type(error).__name__,'error':str(error),
                'winerror':getattr(error,'winerror',None),'retained_payload':str(temporary) if temporary.exists() else None,
                'intended_text_sha256':hashlib.sha256(text.encode(encoding)).hexdigest()}
        # Unique file names do not replace a path held by a progress reader.
        journal=path.parent/'atomic_write_failures'
        failure_path=journal/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid.uuid4().hex[:8]+'.json')
        try:
            journal.mkdir(parents=True,exist_ok=True)
            with failure_path.open('x',encoding='utf-8') as stream:
                json.dump(record,stream,ensure_ascii=False,indent=2);stream.flush()
            record['failure_record']=str(failure_path)
        except OSError as recording_error:
            record['failure_record']=None;record['failure_record_error']=str(recording_error)
        print('ATOMIC_REPORT_NOT_UPDATED '+json.dumps(record,ensure_ascii=False),file=sys.stderr,flush=True)
        if critical:raise AtomicReportError('Critical report not saved: '+str(path)+'; '+str(record['failure_record'])) from error
        return record

def atomic_json(path, value, *, critical=True, **kwargs):
    return atomic_text(path,json.dumps(value,ensure_ascii=False,indent=2),critical=critical,**kwargs)

def atomic_csv(path,rows,fieldnames=None,*,critical=True):
    if not rows:raise ValueError('CSV requires at least one row')
    stream=io.StringIO(newline='')
    writer=csv.DictWriter(stream,fieldnames=fieldnames or list(rows[0]));writer.writeheader();writer.writerows(rows)
    return atomic_text(path,stream.getvalue(),encoding='utf-8-sig',critical=critical)
