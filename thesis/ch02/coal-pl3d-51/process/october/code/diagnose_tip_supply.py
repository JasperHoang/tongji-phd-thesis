"""Audit a rejected tip cluster against its actual captured flow operator.

This is algebraic diagnosis only. It does not invoke the PDE, change a saved
state, advance time, or assert that a different coupled solution is impossible.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect(run: Path) -> dict:
    source = run / "patch_evidence/pressure_observer/latest_event"
    paths = [source / n for n in ("event.json", "state.npz", "actual_FinDiffOprtr.npz")]
    before = {str(p): digest(p) for p in paths}
    event = json.loads(paths[0].read_text(encoding="utf-8"))
    with np.load(paths[1], allow_pickle=False) as archive:
        z = {k: archive[k].copy() for k in archive.files}
    F = sparse.load_npz(paths[2]).tocsr()
    ids = np.asarray(z["global_ids"], dtype=int)
    negative = z["final_p"][ids] < 0
    rows = np.flatnonzero(negative)
    other = np.flatnonzero(~negative)
    if not len(rows):
        raise ValueError("No negative-pressure cluster in captured candidate")
    if not np.all(np.isin(ids[rows], z["to_impose"])):
        raise ValueError("This audit is limited to a rejected imposed-tip cluster")
    actual = F[:, :len(ids)]
    if actual.shape != (len(ids), len(ids)):
        raise ValueError("Unexpected captured flow-operator ordering")
    cut = actual[rows, :][:, other]
    boundaries = other[np.unique(cut.nonzero()[1])]
    internal = actual[rows, :][:, rows]
    internal_column_sum = np.asarray(internal.sum(axis=0)).ravel()
    # A Metzler diffusion operator with nonpositive internal column sums has
    # maximum summed influx at zero cluster pressure for fixed exterior p >= 0.
    offdiag = actual - sparse.diags(actual.diagonal())
    if np.any(offdiag.data < 0) or np.any(internal_column_sum > 0):
        raise ValueError("Captured operator does not meet the bound's assumptions")
    if np.any(z["final_p"][ids[other]] < 0):
        raise ValueError("Exterior includes a second negative-pressure cluster")
    dt = float(z["dt"])
    area = float(z["cell_area"])
    storage = z["final_w"][ids] - z["old_w"][ids]
    leak = z["leakoff"][ids] / area
    injected = z["Q"][ids] * dt / area
    demand = storage + leak - injected
    capacity = float(dt * cut.dot(z["final_p"][ids[other]]).sum())
    pvec = np.r_[z["final_p"][ids], np.zeros(F.shape[1]-len(ids))]
    residual = demand - dt * np.asarray(F.dot(pvec)).ravel()
    missing = max(float(demand[rows].sum()) - capacity, 0.)
    # No second FillF factor: the captured width is whole-cell average.
    report = {
        "source_run": str(run.resolve()),
        "candidate_is_rejected": True,
        "time_advanced": False,
        "PDE_invoked": False,
        "old_time_s": event["summary"]["old_time_s"],
        "candidate_dt_s": dt,
        "negative_tip_cells": ids[rows].tolist(),
        "neighbor_cells": ids[boundaries].tolist(),
        "contact_neighbor_cells": np.intersect1d(ids[boundaries], z["active"]).tolist(),
        "negative_pressure_pa": z["final_p"][ids[rows]].tolist(),
        "required_cluster_volume_m3": float(demand[rows].sum() * area),
        "required_storage_only_m3": float((storage[rows]-injected[rows]).sum() * area),
        "carter_cluster_volume_m3": float(leak[rows].sum() * area),
        "maximum_inflow_with_nonnegative_cluster_pressure_m3": capacity * area,
        "demand_over_maximum_inflow": float(demand[rows].sum()/capacity),
        "storage_only_over_maximum_inflow": float((storage[rows]-injected[rows]).sum()/capacity),
        "supply_shortfall_at_fixed_operator_and_exterior_m3": missing * area,
        "cluster_mass_residual_max_abs_m3": float(np.max(np.abs(residual[rows])) * area),
        "operator_offdiagonal_nonnegative": True,
        "internal_column_sums_nonpositive": True,
        "internal_column_sum_min": float(internal_column_sum.min()),
        "internal_column_sum_max": float(internal_column_sum.max()),
        "bound_scope": "Actual final assembled conductivity and exterior pressures are frozen. This is not a proof of nonexistence for every possible coupled state.",
        "interpretation": "The imposed tip-storage increment alone exceeds the maximum influx at nonnegative tip pressure. Limiting Carter leakoff alone cannot make this frozen candidate admissible. A smaller time step, different converged geometry, or a documented liquid-availability/front coupling would need separate validation.",
        "source_sha256": before,
    }
    after = {str(p): digest(p) for p in paths}
    if after != before:
        raise RuntimeError("Captured files changed during diagnosis")
    report["sources_unchanged"] = True
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = inspect(args.run)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k != "source_sha256"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
