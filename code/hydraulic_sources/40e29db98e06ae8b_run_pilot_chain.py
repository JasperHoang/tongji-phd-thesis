"""Follow pilot hydraulics through transport, frozen prediction and productivity."""
from __future__ import annotations
import csv
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[key]="1"
sys.path.insert(0,str(ROOT/"code"))
CASES=("u020_layered_pi","u020_zero_pi","u052_layered_pi","u072_layered_pi","u052_zero_pi","u072_zero_pi")
from run_proppant_history import replay
from verify_hydraulic import verify
from live_report import update as update_live


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=float),"utf-8")
    temp.replace(path)


def main():
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    status={"started_utc":datetime.now(timezone.utc).isoformat(),"scope":"six pilot cases; not formal134", "cases":{}}
    pending=set(CASES)
    last_report=0.
    while pending:
        if (ROOT/"STOP_CHAIN.flag").exists():
            raise RuntimeError("Pilot downstream chain stop requested")
        # A diagnosed failed result may be replaced by a new isolated attempt.
        # Resolve mappings again so an earlier failure cannot silently remove
        # the replacement from the prospective cohort.
        mappings=json.loads((ROOT/"pilot_results_registry.json").read_text("utf-8")) if (ROOT/"pilot_results_registry.json").exists() else {}
        for case,state in list(status["cases"].items()):
            current=str(Path(mappings.get(case,str(ROOT/"runs"/case))))
            if state.get("hydraulic_directory")!=current:
                pending.add(case)
        for case in CASES:
            if case not in pending:
                continue
            mappings=json.loads((ROOT/"pilot_results_registry.json").read_text("utf-8")) if (ROOT/"pilot_results_registry.json").exists() else {}
            directory=Path(mappings.get(case,str(ROOT/"runs"/case)))
            exit_path=ROOT/"logs"/(case+"_exit.json")
            if directory!=ROOT/"runs"/case:
                if not (directory/"summary.json").exists():continue
                completed=json.loads((directory/"summary.json").read_text("utf-8"))
                execution={"returncode":0 if completed["reached_final_time"] else 1}
            else:
                if not exit_path.exists():continue
                execution=json.loads(exit_path.read_text("utf-8"))
            state={"hydraulic_exit":execution["returncode"],"hydraulic_directory":str(directory)}
            status["cases"][case]=state
            pending.remove(case)
            if execution["returncode"]!=0:
                state["status"]="hydraulic_failed"
            else:
                try:
                    state["hydraulic_check"]=verify(directory)
                    transport=ROOT/"transport"/case
                    if (transport/"summary.json").exists():
                        state["transport"]=json.loads((transport/"summary.json").read_text("utf-8"))
                        if Path(state["transport"]["hydraulic_directory"]).resolve()!=directory.resolve():
                            raise ValueError("Existing transport belongs to an earlier hydraulic attempt; preserve and resolve explicitly")
                    else:
                        state["transport"]=replay(directory,transport,case_id=case)
                    state["status"]="transport_passed"
                except BaseException as error:
                    state.update(status="downstream_gate_failed",error=str(error),traceback=traceback.format_exc())
            write(ROOT/"pilot_chain_status.json",status)
            print(case,state["status"],flush=True)
        if time.monotonic()-last_report>=900:
            update_live();last_report=time.monotonic()
        if pending:
            time.sleep(5)
    accepted=[case for case in CASES if status["cases"][case]["status"]=="transport_passed"]
    status["eligible_cases"]=accepted
    write(ROOT/"pilot_chain_status.json",status)
    if not accepted:
        raise RuntimeError("No complete hydraulic/transport cases meet the productivity input gate")
    # Explicit scientific review of eligibility precedes freezing a cohort.
    # This prevents an unfinished numerical repair from becoming silent sample selection.
    while not (ROOT/"pilot_cohort_frozen.json").exists():
        if (ROOT/"STOP_CHAIN.flag").exists():raise RuntimeError("Pilot chain stop requested before prediction freeze")
        time.sleep(5)
    cohort=json.loads((ROOT/"pilot_cohort_frozen.json").read_text("utf-8"))["eligible_cases"]
    if set(cohort)!=set(accepted):raise ValueError("Reviewed cohort differs from completed transport cases")
    from freeze_pc import freeze
    if not (ROOT/"predictions/prediction_freeze.json").exists():
        freeze(accepted)
    frozen=json.loads((ROOT/"predictions/prediction_freeze.json").read_text("utf-8"))
    if {r["case_id"] for r in frozen["cases"]}!=set(accepted):
        raise ValueError("Frozen prediction cohort differs from prospective eligibility")
    from config import Config
    from dataclasses import replace
    from run_productivity import run_one,run_name
    outputs=[]
    for case in accepted:
        for mode in ("actual","infinite"):
            cfg=replace(Config(),mode=mode)
            target=ROOT/"productivity"/run_name(case,1,cfg)
            if target.exists():
                raise FileExistsError(target)
            try:
                result=run_one(case,1,cfg,ROOT/"productivity",ROOT/"transport")
                outputs.append(result)
            except BaseException as error:
                outputs.append({"case_id":case,"mode":mode,"status":"failed","error":str(error)})
                write(ROOT/"productivity"/(case+"_"+mode+"_failure.json"),{"error":str(error),"traceback":traceback.format_exc()})
            status["productivity"]=outputs
            write(ROOT/"pilot_chain_status.json",status)
            update_live()
    if outputs:
        columns=list(dict.fromkeys(key for row in outputs for key in row))
        with (ROOT/"productivity/runs_summary.csv").open("w",encoding="utf-8-sig",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(outputs)
    if len(accepted)==6:
        from plot_campaign import final_hydraulics,downstream_fields
        final_hydraulics();downstream_fields()
    status.update(finished_utc=datetime.now(timezone.utc).isoformat(),
                  all_six_hydraulic_transport_passed=len(accepted)==6,
                  all_twelve_productivity_runs_completed=len(outputs)==12 and all(r.get("status")=="ok" for r in outputs),
                  formal134_started=False)
    write(ROOT/"pilot_chain_complete.json",status)
    update_live()
    return status


if __name__=="__main__":
    try:
        main()
    except BaseException as error:
        write(ROOT/"pilot_chain_failure.json",{"error":str(error),"traceback":traceback.format_exc()})
        raise
