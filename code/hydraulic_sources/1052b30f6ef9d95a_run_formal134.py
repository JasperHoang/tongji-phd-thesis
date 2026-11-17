"""Run the reviewed 134-position batch with a 15-minute Markdown heartbeat."""
from __future__ import annotations
import concurrent.futures
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"code"))
from live_report import update
from verify_hydraulic import verify


def main():
    formal=ROOT/"formal134"
    ready=json.loads((formal/"readiness.json").read_text("utf-8"))
    if not ready.get("passed"):
        raise RuntimeError("Pilot/convergence review is incomplete; formal PDE not launched")
    registry=json.loads((formal/"registry.json").read_text("utf-8"))
    check=json.loads((formal/"input_check.json").read_text("utf-8"))
    if not check["passed"] or len(registry["cases"])!=134:raise ValueError("134 input check missing")
    if (formal/"launch.json").exists():raise FileExistsError("Formal launch exists; inspect outcomes before declaring a resume")
    logs=formal/"logs";logs.mkdir(exist_ok=True)
    lock=threading.Lock();finished=threading.Event();outcomes=[]
    def refresh():
        with lock:update()
    def heartbeat():
        while not finished.wait(900):
            try:refresh()
            except Exception as error:
                # Keep the logger alive if a transient file read/write fails.
                # Preserve the failure instead of silently dropping all future updates.
                with (formal/"reporter_errors.jsonl").open("a",encoding="utf-8") as stream:
                    stream.write(json.dumps({"utc":datetime.now(timezone.utc).isoformat(),"error":repr(error)})+"\n")
    (formal/"launch.json").write_text(json.dumps({"started_utc":datetime.now(timezone.utc).isoformat(),"workers":3,"count":134,
        "report_interval_s":900,"readiness_sha256":hashlib.sha256((formal/"readiness.json").read_bytes()).hexdigest()},indent=2),"utf-8")
    reporter=threading.Thread(target=heartbeat,daemon=True)
    def run(job):
        if (formal/"STOP.flag").exists():return {"case_id":job["case_id"],"status":"not_launched_stop_requested"}
        config=Path(job["config"]);out=Path(job["output"])
        if hashlib.sha256(config.read_bytes()).hexdigest()!=job["config_sha256"]:raise ValueError("Configuration changed after preparation")
        if out.exists():raise FileExistsError(out)
        start=time.time();case=job["case_id"]
        with (logs/(case+".log")).open("wb") as stream:
            proc=subprocess.Popen([sys.executable,"-I","-B","-X","utf8","-u",str(ROOT/"code/run_hydraulic.py"),"--config",str(config),"--output",str(out)],
                                   cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            record={"case_id":case,"pid":proc.pid,"started_epoch":start,"Q_m3_s":.02,"target_s":120.,"config_sha256":job["config_sha256"]}
            (logs/(case+"_launch.json")).write_text(json.dumps(record,indent=2),"utf-8")
            while proc.poll() is None:
                if (formal/"STOP.flag").exists():proc.terminate();break
                time.sleep(1)
            result=proc.wait()
        record.update(returncode=result,wall_s=time.time()-start,status="native_completed" if result==0 else "failed_or_interrupted")
        if result==0:
            try:record["verification"]=verify(out);record["status"]="numerical_checks_passed"
            except BaseException as error:record.update(status="verification_failed",error=str(error))
        (logs/(case+"_exit.json")).write_text(json.dumps(record,indent=2),"utf-8")
        with lock:
            outcomes.append(record)
            temp=formal/"execution.tmp";temp.write_text(json.dumps(outcomes,indent=2),"utf-8");temp.replace(formal/"execution.json")
            update()
        print(json.dumps(record),flush=True)
        return record
    try:
        refresh();reporter.start()
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(run,registry["cases"]))
        (formal/"completed.json").write_text(json.dumps({"finished_utc":datetime.now(timezone.utc).isoformat(),"resolved_jobs":len(outcomes),
             "passed":sum(r["status"]=="numerical_checks_passed" for r in outcomes),"all_134_passed":len(outcomes)==134 and all(r["status"]=="numerical_checks_passed" for r in outcomes)},indent=2),"utf-8")
    except BaseException as error:
        (formal/"driver_failure.json").write_text(json.dumps({
            "failed_utc":datetime.now(timezone.utc).isoformat(),
            "type":type(error).__name__,"message":str(error),
            "resolved_jobs":len(outcomes),
            "note":"Batch driver stopped unexpectedly; inspect individual launch/exit records before any restart."
        },ensure_ascii=False,indent=2),"utf-8")
        raise
    finally:finished.set();refresh()


if __name__=="__main__":main()
