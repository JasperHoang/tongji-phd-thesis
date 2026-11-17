"""Prepare the complete 134-position registry without launching formal PDE jobs."""
from pathlib import Path
import hashlib
import json
import shutil
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PROJECT=Path(r"G:\thesis_code\Fortran转Python_sr311")
SOURCE=PROJECT/"research/b106_depth_sweep_134_20261011/sources_registry_134.json"
registry=json.loads(SOURCE.read_text("utf-8"))["cases"]
assert {r["case_id"] for r in registry}=={f"u{i:03d}" for i in range(134)}
manifest=[]


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(source,target,expected=None):
    value=digest(source)
    if expected is not None and value!=expected:raise ValueError("Source SHA mismatch: "+str(source))
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if digest(target)!=value:raise FileExistsError(target)
    else:shutil.copy2(source,target)
    manifest.append({"source":str(source),"target":str(target),"sha256":value})
    return str(target)


cases=[]
for row in registry:
    source=Path(row["current_analysis"]["source_snapshot"]).parent/"config.json"
    original=ROOT/"inputs/original_configs/formal134"/(row["case_id"]+".json")
    freeze(source,original)
    cfg=json.loads(source.read_text("utf-8-sig"))
    geo=cfg["geology"]
    for role in ("geometry","properties","parent","field"):
        p=Path(geo[role+"_file"])
        geo[role+"_file"]=freeze(p,ROOT/"inputs/geology"/p.name,geo[role+"_sha256"])
    extension=False
    if geo["provider"]=="b106_bottom_hold_extended_parent_experiment":
        geo["provider"]="b106_vertical_hold_extended_parent"
        ext=geo["extension"]
        p=Path(ext["parent_file"])
        ext["parent_file"]=freeze(p,ROOT/"inputs/geology"/p.name,ext["parent_sha256"])
        with np.load(ext["parent_file"],allow_pickle=False) as z:
            ext["depth_min_m"]=float(z["relative_depth_m"].min())
        ext["Carter_policy"]="K135 coefficient hold outside native bottom; synthetic control, not measured stratigraphy"
        extension=True
    elif geo["provider"]!="b106_native_frozen":
        raise ValueError("Undeclared provider: "+geo["provider"])
    cfg.update(name=row["case_id"]+"_layered_120s_pi",final_time_s=120.,snapshot_times_s=[3.,10.,30.,60.,90.,120.],
               actual_max_dt_s=1.,max_time_steps=10000,compute_backend="cpu_cached",active_index_optimization=True,
               strict_final_time=True,front_state_guard=True,enforce_scheduled_times=True,
               material_sampling="cellwise",seed_initialization="elastic_equilibrated_M_width",
               front_scheme="implicit",leakoff_constraint="outflow_only_layer_pore_pressure_plus_1Pa")
    cfg["description"]="Prospective 134-position layered-Carter 120-s run, with explicit native/synthetic provenance; formal launch awaits pilot and convergence review."
    assert cfg["injection_rate_m3_s"]==.02 and cfg["viscosity_pa_s"]==.03
    geo.update(carter_layer_file=str(ROOT/"inputs/layer_carter.csv"),carter_layer_sha256=digest(ROOT/"inputs/layer_carter.csv"),carter_multiplier=1.)
    geo["scenario_assumptions"]["Carter"]="Per-layer G0 estimates; single-face CL, Cprime=2CL; not measured calibration"
    cfgpath=ROOT/"formal134/configs"/(row["case_id"]+".json")
    cfgpath.parent.mkdir(parents=True,exist_ok=True)
    if cfgpath.exists():raise FileExistsError(cfgpath)
    cfgpath.write_text(json.dumps(cfg,ensure_ascii=False,indent=2),"utf-8")
    cases.append({"case_id":row["case_id"],"u_m":row["u_m"],"config":str(cfgpath),"config_sha256":digest(cfgpath),
                  "output":str(ROOT/"formal134/runs"/row["case_id"]),"contains_synthetic_extension_in_domain":extension,
                  "status":"prepared_not_launched"})
result={"source_registry":str(SOURCE),"source_registry_sha256":digest(SOURCE),"case_count":len(cases),
        "formal_PDE_launched":False,"cases":cases}
(ROOT/"formal134/registry.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),"utf-8")
(ROOT/"formal134/input_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),"utf-8")
print(json.dumps({"prepared":len(cases),"synthetic_domain_cases":sum(r["contains_synthetic_extension_in_domain"] for r in cases),"launched":False}))
