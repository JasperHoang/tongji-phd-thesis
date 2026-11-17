"""Bound task admission using actual process memory; no scientific model changes."""
from dataclasses import dataclass, field
from pathlib import Path
import concurrent.futures, ctypes, math, os, subprocess, threading, time
import psutil
from atomic_reports import atomic_json

GIB=1024**3
MAX_WORKERS=24
THREADS_PER_WORKER=1
RESERVE_BYTES=12*GIB
STARTUP_PRODUCTION_WORKERS=4
ADMISSION_INTERVAL_S=2.
CONTEXT=threading.local()

@dataclass
class Slot:
    index:int
    label:str
    stage:str
    lock:object=field(default_factory=threading.Lock)
    launched:bool=False
    current_wset:int=0
    peak_wset:int=0
    memory_error:str|None=None
    samples:int=0
    child_returncode:int|None=None

    def snapshot(self):
        with self.lock:
            return {k:getattr(self,k) for k in ('index','label','stage','launched','current_wset','peak_wset','memory_error','samples','child_returncode')}

def memory_fields(info,*,allow_zero=False):
    current=getattr(info,'rss',None)
    peak=getattr(info,'peak_wset',None)
    if not isinstance(current,int) or not isinstance(peak,int) or current<0 or peak<=0 or peak<current or (current==0 and not allow_zero):
        raise ValueError('Actual Windows rss/peak_wset is unavailable or invalid')
    return current,peak

def process_memory(process):
    # Popen retains this Windows process HANDLE after exit. It cannot be confused
    # with another process that reuses the same PID, and retains the lifetime peak.
    if os.name!='nt' or not hasattr(process,'_handle'):raise ValueError('Original Windows Popen handle unavailable')
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(name,ctypes.c_size_t) for name in (
            'PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage',
            'QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
        @property
        def rss(self):return int(self.WorkingSetSize)
        @property
        def peak_wset(self):return int(self.PeakWorkingSetSize)
    counters=Counters();counters.cb=ctypes.sizeof(counters)
    function=ctypes.WinDLL('psapi',use_last_error=True).GetProcessMemoryInfo
    function.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
    function.restype=wintypes.BOOL
    if not function(wintypes.HANDLE(int(process._handle)),ctypes.byref(counters),counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return memory_fields(counters,allow_zero=True)

def available_memory():
    value=psutil.virtual_memory().available
    if not isinstance(value,int) or value<=0:raise ValueError('Available host memory is unavailable')
    return value

def admission_decision(available,active,budget,*,maximum=MAX_WORKERS,reserve=RESERVE_BYTES):
    """Available RAM already excludes RSS; reserve only its unfulfilled part."""
    if not isinstance(budget,int) or budget<=0:raise ValueError('Positive per-task memory reservation required')
    if not isinstance(available,int) or available<=0:return False,'host_memory_unavailable',None
    if len(active)>=maximum:return False,'worker_limit',None
    if any(s['launched'] and (s['samples']==0 or s['memory_error'] is not None) for s in active):
        return False,'active_process_memory_unavailable',None
    unfulfilled=sum(max(0,budget-int(s['current_wset'])) for s in active)
    after=available-unfulfilled-budget
    return after>=reserve,('admit' if after>=reserve else 'memory_reserve'),dict(
        available_bytes=available,unfulfilled_active_reservation_bytes=unfulfilled,
        next_task_reservation_bytes=budget,remaining_after_reservations_bytes=after,reserve_bytes=reserve)

def wait_with_memory(process,*,memory_reader=process_memory,poll_s=1.):
    """Retain real exit code and last observed OS lifetime working-set peak."""
    slot=getattr(CONTEXT,'slot',None)
    if slot:
        with slot.lock:slot.launched=True
    peak=0;samples=0;errors=[];last_error=None
    def sample(allow_zero=False):
        nonlocal peak,samples,last_error
        try:
            current,observed_peak=memory_reader(process)
            if current<0 or observed_peak<=0 or observed_peak<current or (current==0 and not allow_zero):raise ValueError('Invalid process memory sample')
            peak=max(peak,int(observed_peak));samples+=1;last_error=None
            if slot:
                with slot.lock:
                    slot.current_wset=int(current);slot.peak_wset=max(slot.peak_wset,int(observed_peak))
                    slot.samples+=1;slot.memory_error=None
        except Exception as error:
            last_error=type(error).__name__+': '+str(error)
            if not errors or errors[-1]!=last_error:errors.append(last_error)
            if slot:
                with slot.lock:slot.memory_error=last_error
    while process.poll() is None:
        sample()
        try:process.wait(timeout=poll_s)
        except subprocess.TimeoutExpired:pass
    code=process.wait()
    # Read through the same retained HANDLE; zero final working set is valid.
    sample(allow_zero=True)
    if slot:
        with slot.lock:
            slot.child_returncode=code
            slot.current_wset=0
            slot.memory_error=None if samples else last_error
    return code,dict(peak_wset_bytes=peak if samples else None,memory_samples=samples,
        measurement='GetProcessMemoryInfo on original retained Popen HANDLE; lifetime PeakWorkingSetSize, including post-exit read',
        memory_sample_errors=errors,measurement_available=samples>0)

def run_bounded(items,worker,*,stage,root):
    if stage not in ('transport','production'):raise ValueError(stage)
    items=list(items);root=Path(root);dest=root/'resource_admission'/f'{stage}.json'
    results=[None]*len(items);active={};completed=[];events=[]
    next_index=0;max_observed_workers=0;next_admit=0.;last_write=0.
    measured_peak=0;calibrated=stage=='transport';last_gate={};failure=None
    def budget():
        return max(GIB,math.ceil(1.5*measured_peak)) if stage=='transport' else (max(2*GIB,math.ceil(1.5*measured_peak)) if calibrated else 4*GIB)
    def persist(event):
        nonlocal last_write
        value=dict(stage=stage,event=event,observed_epoch=time.time(),max_workers=MAX_WORKERS,
            threads_per_worker=THREADS_PER_WORKER,system_reserve_bytes=RESERVE_BYTES,
            minimum_admission_interval_s=ADMISSION_INTERVAL_S,production_first_batch=STARTUP_PRODUCTION_WORKERS,
            calibrated_from_real_completed_tasks=calibrated if stage=='production' else None,
            current_task_reservation_bytes=budget(),observed_max_peak_wset_bytes=measured_peak,
            admitted_count=next_index,completed_count=len(completed),pending_count=len(items)-next_index,
            active=[slot.snapshot() for slot in active.values()],max_observed_workers=max_observed_workers,
            completed=completed,events=events,last_admission_decision=last_gate,
            admission_failure=None if failure is None else type(failure).__name__+': '+str(failure),
            scientific_parameters_changed=False,active_tasks_terminated=False)
        atomic_json(dest,value,critical=True);last_write=time.monotonic()
    def invoke(slot,item):
        CONTEXT.slot=slot
        try:return worker(item)
        finally:CONTEXT.slot=None
    persist('stage_started')
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        while next_index<len(items) or active:
            for future in list(active):
                slot=active[future]
                if not future.done():continue
                record=slot.snapshot()
                try:results[slot.index]=future.result()
                except BaseException as error:
                    record['worker_exception']=type(error).__name__+': '+str(error)
                    if failure is None:failure=error
                completed.append(record);del active[future]
                measured_peak=max(measured_peak,record['peak_wset'])
                events.append(dict(event='completed',epoch=time.time(),index=slot.index,label=slot.label,
                                   child_returncode=record['child_returncode'],peak_wset_bytes=record['peak_wset'] or None))
                persist('task_completed')
                if record['samples']==0 and next_index<len(items):
                    if failure is None:failure=RuntimeError('Task ended without actual memory samples; no further tasks admitted')
            for slot in active.values():measured_peak=max(measured_peak,slot.snapshot()['peak_wset'])
            if failure is not None:
                last_gate=dict(reason='failure_no_new_admission_drain_existing')
                if active:
                    if time.monotonic()-last_write>=30:persist('draining_existing_tasks')
                    time.sleep(.2);continue
                break
            if stage=='production' and not calibrated and len(completed)>=min(STARTUP_PRODUCTION_WORKERS,len(items)):
                if any(c['samples']==0 for c in completed):
                    failure=RuntimeError('Production calibration has no actual memory sample; no further tasks admitted');continue
                if not any(c['child_returncode']==0 for c in completed):
                    failure=RuntimeError('First real production tasks failed; no memory-based expansion');continue
                calibrated=True;events.append(dict(event='production_calibrated',epoch=time.time(),peak_wset_bytes=measured_peak,budget_bytes=budget()));persist('production_calibrated')
            if next_index>=len(items):
                if active:time.sleep(.2)
                continue
            now=time.monotonic()
            first_batch_pending=stage=='production' and not calibrated and next_index>=STARTUP_PRODUCTION_WORKERS
            if first_batch_pending:last_gate=dict(reason='await_first_four_real_completions')
            elif now>=next_admit:
                snapshots=[s.snapshot() for s in active.values()]
                try:available=available_memory()
                except Exception as error:available=None;last_gate=dict(memory_error=type(error).__name__+': '+str(error))
                allowed,reason,detail=admission_decision(available,snapshots,budget())
                last_gate=dict(reason=reason,details=detail)
                if allowed:
                    item=items[next_index]
                    label=item.get('case_id',str(next_index)) if isinstance(item,dict) else str(item)
                    slot=Slot(next_index,label,stage)
                    future=pool.submit(invoke,slot,item);active[future]=slot
                    events.append(dict(event='admitted',epoch=time.time(),index=next_index,label=label,budget_bytes=budget(),decision=detail))
                    next_index+=1;next_admit=now+ADMISSION_INTERVAL_S
                    max_observed_workers=max(max_observed_workers,len(active));persist('task_admitted')
            if time.monotonic()-last_write>=30:persist('waiting_or_running')
            time.sleep(.2)
    if failure is not None:
        persist('stage_failed');raise failure
    persist('stage_completed')
    return results
