"""Inspect captured partial wet-face histories without declaring run acceptance."""
from __future__ import annotations

from datetime import datetime
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from numerics_v15.wet_flux_candidate import matrix


def audit(folder: Path) -> dict:
    index_path = folder / "accepted_history/index.json"
    index_bytes = index_path.read_bytes()
    entries = json.loads(index_bytes)["steps"]
    results = []
    for entry in entries:
        path = index_path.parent / entry["file"]
        raw = path.read_bytes()
        with np.load(BytesIO(raw), allow_pickle=False) as state:
            if "wet_assembly_width_m" not in state.files:
                continue
            ids = state["ids"]
            width, pressure = state["width_m"], state["pressure_pa"]
            assert hashlib.sha256(width.tobytes()).hexdigest() == entry["state_key"][1]
            assert hashlib.sha256(pressure.tobytes()).hexdigest() == entry["state_key"][2]
            operator = csr_matrix((state["F_data"], state["F_indices"], state["F_indptr"]),
                                  shape=tuple(state["F_shape"]))
            rebuilt = matrix(state["wet_assembly_width_m"], ids, float(state["wet_mu_prime"]),
                             state["wet_global_neighbors"], float(state["hx_m"]), float(state["hy_m"]),
                             state["wet_in_crack"], state["wet_local_neighbors"],
                             state["wet_area_fraction"], state["wet_face_fraction"]).tocsr()
            relative = float(np.max(np.abs((rebuilt - operator).data), initial=0.)) / max(
                float(np.max(np.abs(operator.data), initial=0.)), 1e-300)
            area, dt = float(state["hx_m"] * state["hy_m"]), float(state["dt_s"])
            residual = ((width[ids] - state["old_width_m"][ids]) * area
                        - dt * (operator[:, :len(ids)] @ pressure[ids] * area + state["source_m3_s"][ids])
                        + state["actual_leakoff_m3"][ids])
            local_ratio = float(np.abs(residual).sum() / max(dt * state["source_m3_s"].sum(), 1e-15))
            outside = int(np.count_nonzero((state["wet_area_fraction"] <= 0)
                                           & (state["wet_assembly_width_m"] > 1e-12)))
            results.append({"time_s": float(state["time_s"]), "file": entry["file"],
                            "sha256": hashlib.sha256(raw).hexdigest(),
                            "operator_reconstruction_relative": relative,
                            "positive_assembly_width_outside_wet_area_cells": outside,
                            "local_L1_over_step_input": local_ratio,
                            "minimum_absolute_pressure_pa": float(pressure[state["active"]].min())})
    assert results, "No captured wet-face operator states"
    result = {
        "checked_local": datetime.now().astimezone().isoformat(),
        "case": folder.name, "captured_branch_final_time_s": entries[-1]["time_s"],
        "captured_index_sha256": hashlib.sha256(index_bytes).hexdigest(),
        "index_unchanged_during_audit": index_path.read_bytes() == index_bytes,
        "wet_states_checked": len(results),
        "max_operator_reconstruction_relative": max(r["operator_reconstruction_relative"] for r in results),
        "max_local_L1_over_step_input": max(r["local_L1_over_step_input"] for r in results),
        "outside_wet_area_violations": sum(r["positive_assembly_width_outside_wet_area_cells"] for r in results),
        "captured_state_checks_passed": all(r["operator_reconstruction_relative"] <= 1e-12
            and r["local_L1_over_step_input"] <= 1e-3
            and r["positive_assembly_width_outside_wet_area_cells"] == 0
            and r["minimum_absolute_pressure_pa"] >= 0 for r in results),
        "full_run_accepted": False,
        "scope": "Partial captured branch only, possibly later superseded by rollback. No 45s/120s completion or downstream authorization is implied.",
        "audit_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "states": results,
    }
    target = ROOT / "运行记录" / (folder.name + "_湿面算子部分历史核查.json")
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf-8")
    return {key: value for key, value in result.items() if key != "states"}


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), ensure_ascii=False, indent=2))
