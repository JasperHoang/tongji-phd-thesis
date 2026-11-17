"""Validated 120-s history-transport input; no 90-s historical registry fallback."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
PROPPANT_DIR = BASE_DIR.parents[1] / "transport"
MD_ORIGIN_M, MD_SCALE = 1818., 143.38/143.31
PL3D_T_END_S = 120.


def to_MD(u):
    return MD_ORIGIN_M+np.asarray(u,dtype=float)*MD_SCALE


@dataclass(frozen=True)
class CaseInput:
    case_id: str
    scheme_index: int
    scheme_name: str
    d_p_m: float
    phi_inj: float
    x: np.ndarray
    u: np.ndarray
    width: np.ndarray
    fracture: np.ndarray
    w_p: np.ndarray
    sigma_h: np.ndarray
    source_x: float
    source_u: float
    snapshot_sha256: str
    proppant_file: str
    proppant_sha256: str


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_case(case_id, scheme_index=1, proppant_dir=PROPPANT_DIR, source_mode="hydraulic_source_cell"):
    folder=Path(proppant_dir)/case_id
    report=json.loads((folder/"summary.json").read_text("utf-8"))
    if not report["passed"] or abs(report["t_end_s"]-120)>1e-8 or report["relative_solid_balance"]>1e-8:
        raise ValueError("Proppant run has not passed the complete 120-s chain")
    snapshot=Path(report["final_snapshot"])
    digest=_sha256(snapshot)
    pfile=folder/"fields.npz"
    with np.load(pfile,allow_pickle=False) as file:
        p={key:file[key] for key in file.files}
    if str(p["case_id"])!=case_id or str(p["snapshot_sha256"])!=digest or int(p["scheme_index"])!=scheme_index:
        raise ValueError("Proppant provenance differs from requested case and hydraulic snapshot")
    if str(p["source_mode"])!=source_mode or abs(float(p["t_end_s"])-120)>1e-8:
        raise ValueError("Wrong source policy or pumping duration")
    with np.load(snapshot,allow_pickle=False) as z:
        nx,ny=int(z["nx"]),int(z["ny"])
        depth=z["depth_m"].reshape(ny,nx)
        order=np.argsort(depth[:,0])
        active=z["active"].reshape(ny,nx)[order]
        width=np.where(active,z["aperture_m"].reshape(ny,nx)[order],0.)
        x=z["x_m"].reshape(ny,nx)[0]
        u=depth[order,0]
        stress=z["stress_pa"].reshape(ny,nx)[order]
        sx,su=float(z["source_actual_x_m"]),float(z["source_actual_depth_m"])
        if abs(float(z["time_s"])-120)>1e-8:
            raise ValueError("Final hydraulic snapshot is not 120 s")
    for key,expected in (("width_m",width),("fracture",active),("x_m",x),("u_m",u),("sigma_h_pa",stress)):
        if not np.array_equal(p[key],expected):
            raise ValueError("Hydraulic/proppant arrays differ: "+key)
    if abs(float(p["source_x_m"])-sx)>1e-9 or abs(float(p["source_u_m"])-su)>1e-9:
        raise ValueError("Source position mismatch")
    phib=p["phib"]
    if np.any(~np.isfinite(phib)) or np.any(phib < 0) or np.any(phib>1+1e-8) or np.any(phib[~active]>0):
        raise ValueError("Invalid normalized particle concentration")
    # Full hydraulic raster, including unpropped/contacting cells: A_p is never
    # an exchange-area mask or an additional productivity multiplier.
    return CaseInput(case_id,scheme_index,str(p["scheme_name"]),float(p["d_p_m"]),float(p["phi_inj"]),
                     x,u,width,active,phib*width,stress,sx,su,digest,str(pfile),_sha256(pfile))
