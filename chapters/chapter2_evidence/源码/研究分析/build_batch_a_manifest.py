"""Write the batch A run list batchA/manifest.json (research plan 0.3, 1.3(a), 1.2).

Design decisions of 2026-11-05 (task_plan.md A.1a):
- 0.3: 20 parents x 3 independent processes, first attempt only, original time step.
  The 8 parents of 1.3(a) count; the rest are fast parents, half originally accepted.
- 1.3(a): failing parents at 2064, 2067, 2055, 2019, 2034 m; the first time step is
  scaled by the family's own retry factor, 0.8^3 and 0.8^6 (native retries) or 0.5 and
  0.25 (UniqueRetries).
- 1.2: one extra replay per parent with the passive supply capture on; these also show
  whether the capture leaves the replay bit-identical.
Depths the user abandoned (1977, 2013, 2025, 2031, 2046, 2073 m) are excluded.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

RESEARCH = Path(__file__).resolve().parents[1]
BATCH = RESEARCH / "batchA"
ABANDONED = {1977.0, 2013.0, 2025.0, 2031.0, 2046.0, 2073.0}
HALF_FAMILY = ("accelerated_volume_v29", "accelerated_volume_v32", "accelerated_volume_v33",
               "accelerated_volume_v35", "accelerated_volume_v36", "accelerated_volume_v45",
               "accelerated_volume_v52", "accelerated_volume_v67", "accelerated_volume_v181",
               "accelerated_volume_v185")
STEP_REDUCTION = ("equal_volume_20261030/runs/z2064", "equal_volume_20261030/runs/z2067",
                  "equal_volume_20261030/runs/z2055", "equal_volume_20261030/runs/z2019",
                  "runs_coupled_v18/z2067_to120", "runs_coupled_v18/z2055_to120",
                  "runs_coupled_v18/z2034_to120")
# a225 z2019 (v67, the only 0.5-family candidate) was launched through a225/candidate_entry.py,
# which installs a different trial supply and a fixed time step; replaying the inner entry
# is not the same computation (code review 2026-11-05), so it is excluded.
OTHER_FAILED = ("runs_strict_v17/z2010_recovered_strict_dt010", "runs_coupled_v18/z1965_to120",
                "runs_strict_v17/z2049_from60_strict_dt010")
ACCEPTED = ("runs_continuation_v16/z2067_from3_dt025_managed", "runs_strict_v17/z2070_from3_strict_dt010",
            "runs_coupled_v18/z2070_to120", "runs_wet_v24/z2052_to120", "runs_cycle_v26/z2079_to120",
            "equal_volume_20261030/runs/z2070", "a32/r/z2034_q48", "a40/runs/z1968", "a138/runs/z2058",
            "a67/runs/z1989")
# Parents whose first attempt logged supply-infeasible cells (survey of pressure_supply logs).
CAPTURE = ("runs_strict_v17/z2010_recovered_strict_dt010", "runs_strict_v17/z2049_from60_strict_dt010",
           "runs_strict_v17/z1965_from90_strict_dt010", "runs_coupled_v18/z2028_to120",
           "runs_coupled_v18/z2043_to120", "runs_coupled_v18/z2037_to120", "runs_coupled_v18/z2067_to120",
           "equal_volume_20261030/runs/z2055", "equal_volume_20261030/runs/z2061",
           "equal_volume_20261030/runs/z2067")
CAPTURE_LIMIT = 200
FAMILY_TAG = {"full_state_time_refinement": "v16", "strict_actual_step": "v17", "globalized_front": "v18",
              "wet_area_face_direct": "v24", "wet_area_face_cycle": "v26", "equal_volume_two_rate": "v27"}


def tag(mode: str) -> str:
    for prefix, name in FAMILY_TAG.items():
        if mode.startswith(prefix):
            return name
    return "v" + mode.split("_")[2].lstrip("v") if mode.startswith("accelerated_volume_v") else "vx"


def cap(first_wall_s: float, factor: float = 1.0) -> float:
    """Wall cap: setup allowance plus room for a slower first attempt at a smaller step.

    A.2 smoke (2026-11-05): setup before attempt 1 took 4.7 s and the whole process
    10-12 s for v16/v17 parents; 300 s leaves room for larger checkpoints and 6 runs
    sharing the disk.
    """
    return round(300.0 + (3.0 if factor == 1.0 else 6.0) * first_wall_s)


def main() -> int:
    survey = {row["run_dir"]: row for row in csv.DictReader((BATCH / "survey/runs.csv").open(encoding="utf-8-sig"))}
    wrapped = set(json.loads((BATCH / "survey/wrapper_launched.json").read_text(encoding="utf-8")))
    items = []

    def add(run_dir: str, run_id: str, purpose: str, power: int = 0, base: float = 1.0, capture: int = 0):
        row = survey[run_dir]
        if float(row["depth_m"]) in ABANDONED:
            raise ValueError(f"Abandoned depth in batch A: {run_dir}")
        if row["args_problem"] or row["n_frozen_changed"] != "0" or row["evidence_synced"] != "True":
            raise ValueError(f"Not a usable surveyed run: {run_dir}")
        if run_dir in wrapped:
            raise ValueError(f"Launched through a wrapper script: {run_dir}")
        if len(run_id) > 24:
            raise ValueError(f"run id too long: {run_id}")
        items.append({"run_id": run_id, "original_run": run_dir, "max_attempts": 1, "first_dt_base": base,
                      "first_dt_power": power, "capture_supply": capture,
                      "wall_cap_s": cap(float(row["first_wall_s"]), base ** power), "purpose": purpose,
                      "depth_m": float(row["depth_m"]), "family": tag(row["mode"]),
                      "original_first_status": row["first_outer_status"],
                      "original_first_wall_s": float(row["first_wall_s"])})

    parents = [*STEP_REDUCTION, *OTHER_FAILED, *ACCEPTED]
    if len(set(parents)) != 20:
        raise ValueError("0.3 needs 20 distinct parents")
    for run_dir in parents:
        row = survey[run_dir]
        stem = f"z{int(float(row['depth_m']))}{tag(row['mode'])}"
        for replay in (1, 2, 3):
            add(run_dir, f"r_{stem}_{replay}", "0.3 replay")
    for run_dir in STEP_REDUCTION:
        row = survey[run_dir]
        stem = f"z{int(float(row['depth_m']))}{tag(row['mode'])}"
        half = row["mode"].startswith(HALF_FAMILY)
        base, powers = (0.5, (1, 2)) if half else (0.8, (3, 6))
        for power in powers:
            add(run_dir, f"s_{stem}_p{power}", "1.3(a) step reduction", power, base)
    for run_dir in CAPTURE:
        row = survey[run_dir]
        add(run_dir, f"c_z{int(float(row['depth_m']))}{tag(row['mode'])}", "1.2 supply capture",
            capture=CAPTURE_LIMIT)
    ids = [item["run_id"] for item in items]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate run ids")
    # Short runs first, so failures in the pipeline show up early.
    items.sort(key=lambda item: (item["purpose"] != "0.3 replay", item["original_first_wall_s"]))
    (BATCH / "manifest.json").write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    total = sum(item["wall_cap_s"] for item in items)
    print(json.dumps({"runs": len(items), "by_purpose": {p: sum(i["purpose"] == p for i in items)
                                                        for p in sorted({i["purpose"] for i in items})},
                      "sum_caps_h": round(total / 3600, 2),
                      "sum_original_first_walls_h": round(sum(i["original_first_wall_s"] for i in items) / 3600, 2)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
