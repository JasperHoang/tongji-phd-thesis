"""Continue an exact accepted full state with an explicitly smaller time cap.

Preserve accepted prefix, seed budget, aperture/arrival/contact histories and
cumulative leakoff. Rebuild material and elasticity from frozen inputs. Never
restart from a width image or reset time to zero.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
from datetime import datetime,timezone
import hashlib
import json
import logging
from pathlib import Path
import shutil
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"code"))
import run_hydraulic as driver
import dill
import numpy as np
native=driver.native
from mesh_config import make_mesh,source_coordinates
from geology_factory import load_geology
from solver_compat import keep_matvec_vector
from cellwise_material_adapter import install_cellwise_material_adapter
from front_state_consistency import install_front_state_guard
from scheduled_time_steps import install_scheduled_time_steps
from ehl_operator_cache import install_ehl_operator_cache
from active_index_cache import install_active_index_cache
from continuation_segments import history_segments, segment


def read(path):return json.loads(path.read_text("utf-8-sig"))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--source",type=Path,required=True);ap.add_argument("--checkpoint-time",type=float,required=True);ap.add_argument("--max-dt",type=float,required=True);ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--pressure-model",choices=["active_pore_floor","bounded_outflow_valve"])
    ap.add_argument("--target-time",type=float,default=120.)
    ap.add_argument("--snapshot-times",type=float,nargs="+")
    ap.add_argument("--verified-linear-fallback",action="store_true")
    ap.add_argument("--defer-absolute-pressure-guard",action="store_true")
    ap.add_argument("--wet-face-mobility-candidate",action="store_true")
    args=ap.parse_args()
    source,out=args.source.resolve(),args.output.resolve();out.relative_to(ROOT)
    if out.exists():raise FileExistsError(out)
    parent=read(source/"summary.json")
    cfg=deepcopy(parent["config"])
    old_cap=cfg["actual_max_dt_s"]
    previous_model=cfg.get("leakoff_pressure_model","active_pore_floor")
    if args.pressure_model:cfg["leakoff_pressure_model"]=args.pressure_model
    if args.verified_linear_fallback:cfg["verified_linear_fallback"]=True
    if args.wet_face_mobility_candidate:cfg["wet_face_mobility_candidate"]=True
    if args.defer_absolute_pressure_guard:
        if cfg.get("leakoff_pressure_model") != "bounded_outflow_valve":
            raise ValueError("Deferred intermediate-state guard is only implemented for bounded_outflow_valve")
        cfg["defer_absolute_pressure_guard_to_attempt"]=True
    if not args.checkpoint_time<args.target_time<=120:raise ValueError("Target must be after checkpoint and at most 120 s")
    prefix_segments=history_segments(parent,args.checkpoint_time)
    cfg["final_time_s"]=args.target_time
    requested_snapshots=cfg["snapshot_times_s"] if args.snapshot_times is None else args.snapshot_times
    if any(not 0<v<=args.target_time for v in requested_snapshots):raise ValueError("Invalid declared snapshot time")
    cfg["snapshot_times_s"]=sorted(set([v for v in requested_snapshots if v<=args.target_time]+[args.target_time]))
    if not 0<args.max_dt<=old_cap:raise ValueError("Experimental continuation cap must not exceed parent cap")
    cfg["actual_max_dt_s"]=args.max_dt
    checkpoint=source/"accepted_history"/f"full_state_{args.checkpoint_time:09.3f}.dill"
    with checkpoint.open("rb") as f:fr=dill.load(f)
    if abs(float(fr.time)-args.checkpoint_time)>1e-8:raise ValueError("Checkpoint time differs")
    entries=[r for r in read(source/"accepted_history/index.json")["steps"] if r["time_s"]<=fr.time+1e-9]
    key=(round(float(fr.time),9),driver.sha_array(fr.w),driver.sha_array(fr.pFluid))
    if entries[-1]["state_key"]!=list(key):raise ValueError("Full state is not on the current accepted branch")
    certificates={}
    journal=source/"numerical_evidence/accepted_supply_guard/accepted_supply.jsonl"
    if not journal.exists():
        spool=read(source/"numerical_evidence/ssd_spool.json")
        journal=Path(spool["SSD_stage"])/"accepted_supply_guard/accepted_supply.jsonl"
    for line in journal.read_text("utf-8").splitlines():
        c=json.loads(line)
        if c.get("passed") and not c.get("seed"):
            certificates[(round(c["time_s"],9),c["width_sha256"],c["fluid_pressure_sha256"])]=c
    if key not in certificates:raise ValueError("Full checkpoint lacks exact accepted certificate")
    if certificates[key]["actual_leakoff_sha256"]!=driver.sha_array(fr.LkOff):raise ValueError("Checkpoint leakoff differs")
    out.mkdir(parents=True)
    cfgpath=out/"config.json";driver.write_json(cfgpath,cfg)
    native.record_run_provenance(out,cfgpath)
    historydir=out/"accepted_history";historydir.mkdir()
    for entry in entries:
        shutil.copy2(source/"accepted_history"/entry["file"],historydir/entry["file"])
    driver.write_json(historydir/"index.json",{"accepted_branch_only":True,"steps":entries})
    for path in source.glob("*.npz"):
        with np.load(path,allow_pickle=False) as z:
            keep="time_s" in z and float(z["time_s"])<=fr.time+1e-9
        if keep:shutil.copy2(path,out/path.name)
    for name in ("coordinate_metadata.json","geology_metadata.json","seed_checks.json"):
        if (source/name).exists():shutil.copy2(source/name,out/name)
    driver.install_layer_carter();driver.install_history()
    adapter=guard=scheduler=cache=indices=None
    ctrl=None;manifest={};failure=None
    started=time.perf_counter();logging.basicConfig(level=logging.WARNING)
    try:
        mesh=make_mesh(cfg["mesh"])
        if not np.array_equal(mesh.CenterCoor,fr.mesh.CenterCoor):raise ValueError("Rebuilt mesh differs")
        fr.mesh=mesh
        geology=load_geology(cfg,cfgpath)
        fields=geology.vector_fields(mesh.CenterCoor[:,0],mesh.CenterCoor[:,1])
        ep=cfg["young_modulus_pa"]/(1-cfg["poisson_ratio"]**2)
        mat=native.MaterialProperties(mesh,ep,toughness=fields["toughness_pa_sqrt_m"],confining_stress=fields["stress_pa"],Carters_coef=fields["carter_m_sqrt_s"],minimum_width=1e-8)
        adapter=install_cellwise_material_adapter(mat,geology)
        fluid=native.FluidProperties(viscosity=cfg["viscosity_pa_s"])
        inj=native.InjectionProperties(cfg["injection_rate_m3_s"],mesh,source_coordinates=source_coordinates(cfg))
        sim=native.SimulationProperties();sim.finalTime=args.target_time;sim.terminating_criterion=lambda f:f.time<sim.finalTime
        sim.set_solTimeSeries(np.asarray(cfg["snapshot_times_s"]));sim.plotFigure=False;sim.plotVar=[];sim.saveToDisk=True;sim.set_outputFolder(str(out/"upstream"));sim.log2file=False
        sim.frontAdvancing="implicit";sim.projMethod="LS_continousfront";sim.useBlockToeplizCompression=True;sim.EHL_iter_lin_solve=True;sim.enableRemeshing=False
        sim.tmStpPrefactor=cfg["time_step_prefactor"];sim.timeStepLimit=args.max_dt;sim.forceTmStpLmtANDLmtAdvTo2cells=True;sim.maxTimeSteps=cfg["max_time_steps"]
        C=native.load_isotropic_elasticity_matrix_toepliz(mesh,ep,C_precision=np.float64,Kernel="R0");keep_matvec_vector(C)
        ctrl=native.ExportController(fr,mat,fluid,inj,sim,C=C,config=cfg,output_dir=out,initial_volume=parent["seed_volume_m3"],initial_time=parent["seed_time_s"])
        ctrl.geology_provider=geology;ctrl.material_refresh_adapter=adapter;ctrl.campaign_history=entries;ctrl.continuation_certificates=certificates
        import csv
        hist=list(csv.DictReader((source/"history.csv").open(encoding="utf-8-sig")))
        # AcceptedOutputHistory stores native typed values; reconstruct them through
        # the exact saved accepted states' source rows and known field types.
        typed=[]
        for row in hist:
            if float(row["time_s"])>fr.time+1e-9:continue
            typed.append({k:(v=="True" if v in ("True","False") else float(v)) for k,v in row.items()})
        ctrl.output_history.rows[:]=typed;ctrl.history=ctrl.output_history.rows;ctrl.write_history()
        guard=install_front_state_guard();ctrl.front_state_guard=guard
        scheduler=install_scheduled_time_steps(cfg["snapshot_times_s"],args.target_time);ctrl.scheduled_time_steps=scheduler
        cache=install_ehl_operator_cache();indices=install_active_index_cache()
        frozen=[]
        launch_sources=read(ROOT/'implementation_manifest.json')['files']
        for entry in launch_sources:
            path=ROOT/entry['file']
            if sha(path)!=entry['sha256']:raise RuntimeError('Frozen launch source changed: '+entry['file'])
            target=out/'s'/entry['file'];target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,target)
            if sha(target)!=entry['sha256']:raise RuntimeError('Source snapshot copy mismatch')
            frozen.append({'path':entry['file'],'snapshot':str(target.relative_to(out)),'sha256':sha(target)})
        manifest={"source":str(source),"checkpoint":str(checkpoint),"checkpoint_sha256":sha(checkpoint),"checkpoint_time_s":float(fr.time),"prefix_max_dt_s":old_cap,
                  "tail_max_dt_s":args.max_dt,"target_absolute_time_s":args.target_time,"complete_fracture_state_restored":True,"controller_rollback_queue_rebuilt":True,
                  "seed_budget_preserved":True,"layer_Carter_coefficients_unchanged":True,"pressure_model_before":previous_model,
                  "pressure_model_after":cfg.get("leakoff_pressure_model","active_pore_floor"),
                  "constitutive_parameters_unchanged":previous_model==cfg.get("leakoff_pressure_model","active_pore_floor"),
                  "history_segments":prefix_segments+[segment(cfg,float(fr.time),args.target_time)],
                  "started_utc":datetime.now(timezone.utc).isoformat(),"code":frozen}
        driver.write_json(out/"continuation_manifest.json",manifest)
        ctrl.run()
    except BaseException as error:
        failure={'type':type(error).__name__,'message':str(error),'traceback':traceback.format_exc()}
    finally:
        cleanup_errors=[]
        if ctrl is not None:
            try:ctrl.export_state(ctrl.fracture,'last_accepted_state')
            except BaseException as error:cleanup_errors.append({'stage':'export_state','type':type(error).__name__,'message':str(error)})
        for item in (indices,cache,scheduler,guard,adapter):
            if item is None:continue
            try:item.uninstall()
            except BaseException as error:cleanup_errors.append({'stage':'uninstall','type':type(error).__name__,'message':str(error)})
        if cleanup_errors:
            if failure is None:failure={'type':'CleanupError','message':'One or more cleanup actions failed'}
            failure['cleanup_errors']=cleanup_errors
        if failure is not None:driver.write_json(out/'failure.json',failure)
    final=ctrl.fracture if ctrl is not None else fr
    summary={"config":cfg,"seed_time_s":parent["seed_time_s"],"seed_volume_m3":parent["seed_volume_m3"],"wall_time_s":time.perf_counter()-started,
             "reached_final_time":abs(float(final.time)-args.target_time)<1e-7 and failure is None,"final":native.measure(final,parent["seed_volume_m3"],parent["seed_time_s"],cfg),
             "continuation":manifest,"failure":failure}
    driver.write_json(out/"summary.json",summary)
    return 0 if summary["reached_final_time"] else 1


if __name__=="__main__":raise SystemExit(main())
