# -*- coding: utf-8 -*-
"""Read-only check of events.parquet against the raw logs and parent states (phase 0.4 QA).

Draws N random event rows (fixed seed) and for each verifies
  1. the raw log line (file_id, line_no) parses and lists cell_id in the field that
     event_type was taken from,
  2. old_time_s and dt_s equal the raw values exactly,
  3. when parent_npz is set: the parent's saved time equals old_time_s exactly, and the
     cell centre stored in the parent (CenterCoor) equals the table's x_m and
     depth_reference_m - depth_m.

Writes a CSV of the checked rows and prints a pass/fail summary. No PDE is executed.

Usage (sr311 env):
  python -I verify_event_table.py --campaign <root> --events-dir <dir> [--n 50] [--seed 20261104]
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

FIELD = {"infeasible": "infeasible_storage_ids", "new_negative": "new_negative_ids",
         "release": "release_ids", "cycle": "limited_ids"}


def raw_line(path: Path, line_no: int) -> str:
    with io.open(path, encoding="utf-8", errors="replace") as fh:
        for k, line in enumerate(fh, 1):
            if k == line_no:
                return line
    raise IndexError(f"{path} has fewer than {line_no} lines")


def parent_fields(npz: Path):
    schema = json.loads(npz.with_name(npz.stem + "_schema.json").read_text(encoding="utf-8"))
    attrs = schema["attributes"]
    t = attrs["time"]
    time = float.fromhex(t["hex"]) if isinstance(t, dict) and "hex" in t else float("nan")
    with np.load(npz, allow_pickle=False) as z:
        centres = np.array(z[attrs["mesh"]["attributes"]["CenterCoor"]["key"]])
    return time, centres


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", required=True, type=Path)
    ap.add_argument("--events-dir", required=True, type=Path)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261104)
    a = ap.parse_args()
    root = a.campaign.resolve()

    df = pd.read_parquet(a.events_dir / "events.parquet")
    files = pd.read_csv(a.events_dir / "log_files.csv", encoding="utf-8-sig").set_index("file_id")
    pool = df[df.cell_in_mesh]
    sample = pool.sample(n=a.n, random_state=a.seed)
    # make sure every event type with rows appears at least once
    for et in pool.event_type.unique():
        if et not in set(sample.event_type):
            sample = pd.concat([sample, pool[pool.event_type == et].sample(n=1, random_state=a.seed)])

    out = []
    for idx, r in sample.iterrows():
        f = files.loc[int(r.file_id)]
        rec = {"row": int(idx), "file_id": int(r.file_id), "line_no": int(r.line_no),
               "event_type": str(r.event_type), "cell_id": int(r.cell_id)}
        line = raw_line(root / f["path"], int(r.line_no))
        raw = json.loads(line)
        ids = raw.get(FIELD[str(r.event_type)]) or []
        rec["id_in_raw_field"] = int(r.cell_id) in [int(c) for c in ids]
        rec["time_equal"] = float(raw.get("old_time_s")) == float(r.old_time_s)
        rec["dt_equal"] = (raw.get("dt_s") is None and (r.dt_s is None or (isinstance(r.dt_s, float) and math.isnan(r.dt_s)))) \
            or float(raw.get("dt_s")) == float(r.dt_s)
        pnpz = str(r.parent_npz)
        if pnpz:
            ptime, centres = parent_fields(Path(pnpz))
            ref = float(f["depth_reference_m"])
            cx, cy = centres[int(r.cell_id)]
            rec["parent_time_equal"] = ptime == float(r.old_time_s)
            rec["x_equal"] = abs(cx - float(r.x_m)) < 1e-9
            rec["depth_equal"] = abs((ref - cy) - float(r.depth_m)) < 1e-9
        else:
            rec["parent_time_equal"] = rec["x_equal"] = rec["depth_equal"] = None
        checks = [v for k, v in rec.items() if k.endswith(("_equal", "_field")) and v is not None]
        rec["passed"] = all(checks)
        out.append(rec)

    a.events_dir.mkdir(parents=True, exist_ok=True)
    with io.open(a.events_dir / "verification_sample.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    n_parent = sum(1 for o in out if o["parent_time_equal"] is not None)
    summary = {
        "checked": len(out), "passed": sum(o["passed"] for o in out),
        "by_event_type": pd.Series([o["event_type"] for o in out]).value_counts().to_dict(),
        "with_parent_checked": n_parent,
        "failures": [o for o in out if not o["passed"]],
    }
    (a.events_dir / "verification_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0 if summary["passed"] == summary["checked"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
