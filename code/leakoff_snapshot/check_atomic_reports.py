"""Exercise Windows delete-sharing locks and explicit diagnostic failure reports."""
from pathlib import Path
from datetime import datetime
import ctypes, hashlib, json, os, sys, tempfile, threading, time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from atomic_reports import atomic_json, atomic_text, AtomicReportError

ROOT=Path(__file__).resolve().parents[1]

def windows_reader(path):
    from ctypes import wintypes
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.CreateFileW.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,ctypes.c_void_p,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
    kernel.CreateFileW.restype=wintypes.HANDLE
    kernel.CloseHandle.argtypes=[wintypes.HANDLE];kernel.CloseHandle.restype=wintypes.BOOL
    # Read/write sharing is allowed, as with normal readers; delete sharing is not.
    handle=kernel.CreateFileW(str(path),0x80000000,0x1|0x2,None,3,0x80,None)
    if handle==ctypes.c_void_p(-1).value:raise ctypes.WinError(ctypes.get_last_error())
    def close():
        if not kernel.CloseHandle(handle):raise ctypes.WinError(ctypes.get_last_error())
    return close

def main():
    assert os.name=='nt','This receipt requires an actual Windows lock test'
    checks=[]
    with tempfile.TemporaryDirectory(prefix='b106_atomic_report_test_') as temporary:
        root=Path(temporary);p=root/'progress.json';p.write_text('{"old":true}',encoding='utf-8')
        calls=[]
        def controlled_replace(source,target):
            calls.append(1)
            if len(calls)<3:raise PermissionError('controlled transient share lock')
            os.replace(source,target)
        result=atomic_json(p,{'step':1},replace_fn=controlled_replace,sleep_fn=lambda _:None)
        assert result['updated'] and result['attempts']==3 and json.loads(p.read_text())=={'step':1}
        checks.append({'check':'controlled_permission_errors_recover_after_two_retries','passed':True})
        close=windows_reader(p)
        release=threading.Thread(target=lambda:(time.sleep(.12),close()))
        release.start()
        result=atomic_json(p,{'step':2},max_attempts=12,retry_delay_s=.02)
        release.join()
        assert result['updated'] and result['attempts']>=2 and json.loads(p.read_text())=={'step':2}
        checks.append({'check':'actual_Windows_reader_without_delete_sharing_released_then_write_recovers',
                       'passed':True,'attempts':result['attempts']})
        close=windows_reader(p)
        try:
            result=atomic_json(p,{'step':3},critical=False,max_attempts=3,retry_delay_s=.001)
            assert not result['updated'] and result['attempts']==3
            assert json.loads(p.read_text())=={'step':2}
            failure=Path(result['failure_record']);record=json.loads(failure.read_text(encoding='utf-8'))
            assert record['updated'] is False and record['critical'] is False
            payload=Path(record['retained_payload']);assert json.loads(payload.read_text())=={'step':3}
        finally:close()
        checks.append({'check':'persistent_actual_Windows_lock_keeps_old_progress_and_records_retained_pending_payload',
                       'passed':True,'error_type':record['error_type'],'winerror':record['winerror']})
        close=windows_reader(p)
        try:
            try:atomic_json(p,{'step':4},critical=True,max_attempts=2,retry_delay_s=.001)
            except AtomicReportError:pass
            else:raise AssertionError('Critical output failure was silently ignored')
        finally:close()
        checks.append({'check':'persistent_critical_report_failure_raises_and_does_not_claim_success','passed':True})
        result=atomic_json(p,{'step':5},critical=True)
        assert result['updated'] and json.loads(p.read_text())=={'step':5}
        checks.append({'check':'after_lock_release_fresh_report_can_publish_without_modifying_prior_error_records','passed':True})
        md=root/'report.md';atomic_text(md,'新记录\n',critical=True)
        assert md.read_text(encoding='utf-8')=='新记录\n'
    receipt={'checked_local':datetime.now().astimezone().isoformat(),'passed':True,'checks':checks,
             'tested_helper_sha256':hashlib.sha256((ROOT/'code/atomic_reports.py').read_bytes()).hexdigest(),
             'real_Windows_share_locks_used':True,'temporary_fixture_directories_removed':True,
             'no_scientific_simulation_executed':True}
    atomic_json(ROOT/'atomic_report_checks.json',receipt)
    print(json.dumps({'passed':True,'checks':len(checks),'real_Windows_share_locks_used':True},ensure_ascii=False))

if __name__=='__main__':main()
