"""Prospective P_C: read geological reference and initial C only, never production."""
from __future__ import annotations
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"code/productivity"))
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from case_input import load_case, to_MD, MD_SCALE
from config import Config, to_dict
from layer_props import load_layer_table
from model import build_model


def layer_g(md, height, table):
    top=np.array([float(r["top_MD_m"]) for r in table])
    bottom=np.array([float(r["bot_MD_m"]) for r in table])
    # Same tiny layer-boundary reconciliation as the reservoir module.
    top[1:]=bottom[:-1]
    values=np.array([float(r["g_K"]) for r in table])
    low,high=md-.5*height,md+.5*height
    ov=np.maximum(np.minimum(high[:,None],bottom)-np.maximum(low[:,None],top),0.)
    integral=ov@values
    integral += np.maximum(np.minimum(high,top[0])-low,0.)*values[0]
    integral += np.maximum(high-np.maximum(low,bottom[-1]),0.)*values[-1]
    if np.any(values<=0) or not np.all(np.isfinite(integral)):
        raise ValueError("Geological supply reference must be positive")
    return integral/height


def solve_pc(row,col,conductivity,g,perf,hx,hz,mu=.00135,bo=1.28,days=30.,dp=3e6):
    n=len(row)
    lut={(int(r),int(c)):i for i,(r,c) in enumerate(zip(row,col))}
    I,J,V=[],[],[]
    for i,(r,c) in enumerate(zip(row,col)):
        for dr,dc,factor in ((0,1,hz/hx),(1,0,hx/hz)):
            j=lut.get((int(r)+dr,int(c)+dc))
            if j is None:
                continue
            a,b=conductivity[i],conductivity[j]
            trans=2*a*b/(a+b)*factor
            I.extend((i,j,i,j));J.extend((j,i,i,j));V.extend((-trans,-trans,trans,trans))
    sink=mu*g*bo/(days*86400*dp)*(hx*hz)
    A=coo_matrix((V,(I,J)),shape=(n,n)).tocsr()+diags(sink)
    free=~perf
    d=np.ones(n)
    rhs=-A[free][:,perf]@np.ones(perf.sum())
    d[free]=spsolve(A[free][:,free].tocsc(),rhs)
    residual=A[free]@d
    relative=float(np.max(np.abs(residual),initial=0.)/max(np.max(np.abs(rhs),initial=0.),1e-300))
    if not np.all(np.isfinite(d)) or d.min()<-1e-10 or d.max()>1+1e-10 or relative>1e-9:
        raise RuntimeError("P_C solve fails range/residual check; no clipping applied")
    return d,relative


def freeze(cases):
    output=ROOT/"predictions"
    if (output/"prediction_freeze.json").exists():
        raise FileExistsError("Prediction freeze already exists")
    output.mkdir(exist_ok=True)
    cfg=Config()
    tab=load_layer_table(cfg)
    gfile=ROOT/"inputs/geology_layer_gK.csv"
    table=list(csv.DictReader(gfile.open(encoding="utf-8-sig",newline="")))
    rows=[]
    hashes={}
    for case_id in cases:
        case=load_case(case_id,1,ROOT/"transport")
        built=build_model(case,tab,cfg)
        m=built.model
        rr,cc=np.nonzero(case.fracture)
        hx,hz=float(np.diff(case.x)[0]),float(np.diff(case.u)[0])
        g=layer_g(to_MD(case.u[rr]),hz*MD_SCALE,table)
        cond=m.fmap.C(m.sig0)
        d,residual=solve_pc(rr,cc,cond,g,m.perf,hx,hz)
        area=hx*hz
        result={"case_id":case_id,"P_C_m3":float(area*np.sum(g*d)),"P_p_m3":float(area*np.sum(g*(m.fmap.zone==2))),
                "P_all_m3":float(area*np.sum(g)),"A_p_raster_m2":float(area*np.sum(m.fmap.zone==2)),
                "A_raster_m2":float(area*len(rr)),"d_weighted_area_m2":float(area*np.sum(d)),
                "linear_residual":residual,"d_min":float(d.min()),"d_max":float(d.max()),
                "proppant_sha256":case.proppant_sha256,"snapshot_sha256":case.snapshot_sha256}
        result["hydraulic_directory"]=json.loads((ROOT/"transport"/case_id/"summary.json").read_text("utf-8"))["hydraulic_directory"]
        arrays=output/(case_id+"_initial_fields.npz")
        np.savez_compressed(arrays,row=rr,col=cc,perf=m.perf,zone=m.fmap.zone,C_init_um2cm=cond/1e-14,
                            g_m3_per_m2=g,d=d,wp_m=case.w_p[case.fracture],x_m=case.x[cc],u_m=case.u[rr],
                            hx_m=hx,hz_m=hz)
        hashes[arrays.name]=hashlib.sha256(arrays.read_bytes()).hexdigest()
        rows.append(result)
    ranking=sorted(rows,key=lambda r:(-r["P_C_m3"],r["case_id"]))
    for rank,row in enumerate(ranking,1):
        row["rank_P_C"]=rank
    with (output/"P_C_frozen_ranking.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(ranking[0]));writer.writeheader();writer.writerows(ranking)
    freeze_record={"created_utc":datetime.now(timezone.utc).isoformat(),"cases":ranking,"config":to_dict(cfg),
                   "geological_reference_sha256":hashlib.sha256(gfile.read_bytes()).hexdigest(),
                   "initial_field_sha256":hashes,"no_production_outputs_read":True,
                   "eligibility_record_sha256":hashlib.sha256((ROOT/"pilot_cohort_frozen.json").read_bytes()).hexdigest(),
                   "code_sha256":{str(p.relative_to(ROOT/"code")):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                  [ROOT/"code/freeze_pc.py",*sorted((ROOT/"code/productivity").glob("*.py"))]},
                   "scope":"Same-model prospective proxy; no claim of independent field validation. Raster areas match reservoir discretization; d-weighted area is not a 3D drainage volume."}
    (output/"prediction_freeze.json").write_text(json.dumps(freeze_record,ensure_ascii=False,indent=2),"utf-8")
    return freeze_record


if __name__=="__main__":
    print(json.dumps(freeze(sys.argv[1:]),ensure_ascii=False,indent=2))
