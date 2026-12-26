"""Evaluate front interpolation support on frozen geometry only, never restart."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PROJECT = Path(r"G:\thesis_code\Fortran转Python_sr311")


def main() -> None:
    import faulthandler
    faulthandler.dump_traceback_later(45, repeat=True)
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["NUMBA_CACHE_DIR"] = str(Path(os.environ["TEMP"]) / "b106_front_20261008_cache")
    import numpy as np
    import shapely
    from shapely.geometry import LineString
    from shapely.ops import polygonize
    sys.path.insert(0, str(PROJECT / "single_fracture"))
    import bootstrap
    bootstrap.load_solver()
    from mesh_config import make_mesh
    from pyfrac.level_set.FMM import fmm
    from pyfrac.level_set.level_set_utils import get_front_region
    from deep_retry.upstream_v11.incremental_edge_front import interpolator
    print("geometry dependencies loaded", flush=True)
    spec = importlib.util.spec_from_file_location("geometry_evidence_reader",PROJECT / "research/b106_scan_20261008/u013_guard_repro/observer.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    campaign = json.loads((ROOT / "campaign.json").read_text(encoding="utf-8-sig"))
    rows = []
    for case_id in ("z1965", "z1968", "z1974"):
        case = next(x for x in campaign["cases"] if x["case_id"] == case_id)
        run = ROOT / case["run_directory"]
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8-sig"))
        prefix = run / "capture/last_accepted_full"
        schema = json.loads(prefix.with_name(prefix.name+"_schema.json").read_text())
        with np.load(prefix.with_suffix(".npz"),allow_pickle=False) as z:
            old = module.thaw_object({k:z[k].copy() for k in z.files}, schema)
        mesh = make_mesh(cfg["mesh"])
        print(case_id, "frozen geometry loaded", flush=True)
        assert np.array_equal(mesh.CenterCoor,old.mesh.CenterCoor)
        old.mesh = mesh
        poly, = polygonize([LineString(row.reshape(2,2)) for row in old.Ffront])
        scale = max(1.,float(np.max(np.abs(mesh.VertexCoor))))
        edges = mesh.VertexCoor[mesh.Connectivityedgesnodes]

        def phi(seeds: np.ndarray, region: np.ndarray) -> np.ndarray:
            pos = np.setdiff1d(region,old.EltChannel)
            neg = np.setdiff1d(region,pos)
            fm = fmm(mesh)
            fm.solveFMM((seeds,old.EltRibbon),np.unique(np.r_[pos,old.EltRibbon]),mesh)
            inward = np.unique(np.r_[neg,old.EltRibbon])
            fm.solveFMM((-seeds,old.EltRibbon),inward,mesh)
            p=fm.LS.copy(); p[inward] *= -1
            return p

        seeds0=old.sgndDist[old.EltRibbon]
        seeds=seeds0-1.e-8
        region=get_front_region(mesh,old.EltRibbon,seeds)
        for halo in (0,1,2):
            print(case_id, "testing halo", halo, flush=True)
            supported=region.copy()
            for _ in range(halo):
                supported=np.union1d(supported,mesh.NeiElements[supported].ravel())
            before=phi(seeds0,supported);after=phi(seeds,supported)
            finite=np.isfinite(before)&np.isfinite(after)
            delta=np.full_like(before,np.nan);delta[finite]=after[finite]-before[finite]
            maxdelta=float(np.max(np.abs(delta[finite])))
            distances=np.asarray(shapely.distance(shapely.linestrings(edges),poly.boundary))
            ids=np.flatnonzero(distances <= maxdelta+256*np.finfo(float).eps*scale)
            samples=np.stack((edges[ids,0],edges[ids].mean(axis=1),edges[ids,1]),axis=1)
            values=interpolator(mesh,delta)(samples.reshape(-1,2)).reshape(-1,3)
            row={"case_id":case_id,"old_time_s":float(old.time),"halo":halo,
                "region_count":len(supported),"candidate_edge_count":len(ids),
                "nonfinite_edge_samples":int(np.count_nonzero(~np.isfinite(values))),
                "positive_delta_count":int(np.count_nonzero(delta[finite]>1e-12)),
                "transient_simulation":False}
            rows.append(row);print(json.dumps(row),flush=True)
    (ROOT/"diagnostics/recovery_20261028/geometry_support.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
