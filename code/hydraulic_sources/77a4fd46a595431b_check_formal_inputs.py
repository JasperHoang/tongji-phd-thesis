"""Check 134 configuration/input mappings without starting fracture propagation."""
from pathlib import Path
import copy
import hashlib
import json
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"code"))
from run_hydraulic import install_layer_carter
from geology_factory import load_geology
from mesh_config import make_mesh,center_bounds

install_layer_carter()
registry=json.loads((ROOT/"formal134/registry.json").read_text("utf-8"))
cache={}
rows=[]
for case in registry["cases"]:
    path=Path(case["config"])
    assert hashlib.sha256(path.read_bytes()).hexdigest()==case["config_sha256"]
    cfg=json.loads(path.read_text("utf-8"))
    key=json.dumps(cfg["geology"],sort_keys=True)
    if key not in cache:
        cache[key]=load_geology(cfg,path)
    provider=copy.copy(cache[key])
    provider.config=cfg
    provider.depth_reference_m=float(cfg["mesh"]["depth_reference_m"])
    mesh=make_mesh(cfg["mesh"])
    fields=provider.vector_fields(mesh.CenterCoor[:,0],mesh.CenterCoor[:,1])
    assert np.all(fields["carter_m_sqrt_s"]>0) and np.all(fields["reservoir_pressure_pa"]>0)
    native=fields["native_grid_k"]>0
    assert np.array_equal(fields["carter_donor_k"][native],fields["native_grid_k"][native])
    rows.append({"case_id":case["case_id"],"passed":True,"mesh_cells":mesh.NumberOfElts,
                 "native_cells":int(native.sum()),"synthetic_cells":int((~native).sum()),
                 "CL_min":float(fields["carter_m_sqrt_s"].min()),"CL_max":float(fields["carter_m_sqrt_s"].max()),
                 "pi_min_Pa":float(fields["reservoir_pressure_pa"].min()),"pi_max_Pa":float(fields["reservoir_pressure_pa"].max())})
report={"passed":True,"cases":rows,"PDE_launched":False,"scope":"Configuration SHA, full grid layer/terminal-donor Carter and pressure mapping; does not verify transient convergence."}
(ROOT/"formal134/input_check.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),"utf-8")
print(json.dumps({"passed":True,"checked_cases":len(rows),"geology_cache_groups":len(cache),"PDE_launched":False}))
