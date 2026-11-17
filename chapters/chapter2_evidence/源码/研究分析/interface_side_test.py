# -*- coding: utf-8 -*-
"""Read-only: do failures sit in front of stress barriers or in front of stress drops?

Check 20 found failure cells closer to stress interfaces than other tips, with one
interface (2012.0 m) in the opposite direction. This script asks which side of an
interface the failures are on, relative to the direction the front is moving.

For every parent state with logged failures:
  * tips are restricted to vertically facing ones (alpha >= 60 deg), which hold 99 % of
    the failure cells (check 20);
  * the outward direction of each tip (up or down) comes from the parent's level set:
    sgndDist is negative inside the crack, so outward is the side where sgndDist is
    larger (checked per parent against EltChannel);
  * interfaces are the row boundaries the solver actually sees: the midpoint between
    two adjacent cell-centre rows whose sampled (shmin, C_L) segment differs. A tip is
    therefore never exactly on an interface;
  * each tip gets a class from the nearest such boundary within WINDOW_M:
        barrier_ahead   boundary ahead, stress rises when crossing it
        drop_ahead      boundary ahead, stress falls when crossing it
        in_after_rise   boundary behind, the tip is in the higher-stress layer just crossed into
        in_after_drop   boundary behind, the tip is in the lower-stress layer just crossed into
        none            no boundary within WINDOW_M

Statistic: per parent, share of failure cells in a class minus share of same-direction
vertical tips in that class; mean over parents of a case; mean over cases.
Null: every failure cell is replaced by a random vertical tip of the same parent and same
outward direction (k = k_c). The case is the unit.

No PDE is executed and no input file is modified.

Usage (sr311 env):
  python -I interface_side_test.py --events-dir <dir> --layers <csv> --out-dir <dir>
"""
from __future__ import annotations

import argparse
import bisect
import collections
import csv
import io
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from failure_cell_interface_test_v2 import merged_segments  # noqa: E402

SEED = 20261104
N_DRAWS = 5_000
WINDOW_M = 1.0
DEG60 = np.radians(60.0)
CLASSES = ("barrier_ahead", "drop_ahead", "in_after_rise", "in_after_drop", "none")


def load(npz: Path):
    schema = json.loads(npz.with_name(npz.stem + "_schema.json").read_text(encoding="utf-8"))
    at = schema["attributes"]
    keys = {"cc": at["mesh"]["attributes"]["CenterCoor"]["key"], "tips": at["EltTip"]["key"],
            "alpha": at["alpha"]["key"], "sd": at["sgndDist"]["key"], "chan": at["EltChannel"]["key"]}
    with np.load(npz, allow_pickle=False) as z:
        return {k: np.array(z[v]) for k, v in keys.items()}


def row_boundaries(segs, ref: float, ys: np.ndarray):
    """Boundaries between adjacent cell-centre rows whose sampled segment differs.

    Returns depth of each boundary and the stress change when crossing it downward
    (shmin below minus shmin above, MPa).
    """
    tops = [s[0] for s in segs]
    rows = np.unique(np.round(ys, 9))
    depth = ref - rows                      # rows ascending in y -> depth descending
    order = np.argsort(depth)
    depth = depth[order]
    seg = np.array([bisect.bisect_right(tops, d) - 1 for d in depth])
    ok = (seg >= 0) & (seg < len(segs))
    z, dn = [], []
    for i in range(len(depth) - 1):
        if ok[i] and ok[i + 1] and seg[i] != seg[i + 1]:
            z.append(0.5 * (depth[i] + depth[i + 1]))
            dn.append(segs[seg[i + 1]][2] - segs[seg[i]][2])
    return np.array(z), np.array(dn)


def classify(tip_depth: np.ndarray, direction: np.ndarray, bz: np.ndarray, bdn: np.ndarray) -> np.ndarray:
    """direction: +1 moving to greater depth (down), -1 moving up."""
    out = np.full(len(tip_depth), "none", dtype=object)
    if len(bz) == 0:
        return out
    for i, (d, s) in enumerate(zip(tip_depth, direction)):
        rel = (bz - d) * s                  # > 0 ahead, < 0 behind
        k = int(np.argmin(np.abs(rel)))
        if abs(rel[k]) > WINDOW_M:
            continue
        crossing = bdn[k] * s               # stress change when crossing in the moving direction
        if rel[k] > 0:
            out[i] = "barrier_ahead" if crossing > 0 else "drop_ahead"
        else:
            out[i] = "in_after_rise" if crossing > 0 else "in_after_drop"
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events-dir", required=True, type=Path)
    ap.add_argument("--layers", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    a = ap.parse_args()
    segs = merged_segments(a.layers)
    rng = np.random.default_rng(SEED)

    df = pd.read_parquet(a.events_dir / "events.parquet")
    files = pd.read_csv(a.events_dir / "log_files.csv", encoding="utf-8-sig").set_index("file_id")
    d = df[(df.parent_match == "exact") & df.cell_in_mesh & df.event_type.isin(["infeasible", "new_negative"])]
    d = d.assign(depth_ref=files.loc[d.file_id, "depth_reference_m"].to_numpy())

    per_case: Dict[str, Dict[int, List[np.ndarray]]] = {et: collections.defaultdict(list) for et in ("any", "infeasible")}
    null_case: Dict[str, Dict[int, List[np.ndarray]]] = {et: collections.defaultdict(list) for et in ("any", "infeasible")}
    desc = {et: collections.Counter() for et in ("any", "infeasible")}
    tipdesc = collections.Counter()
    near2012 = collections.Counter()
    checks = collections.Counter()
    bound_cache = {}
    t0 = time.perf_counter()
    groups = d.groupby("parent_npz", observed=True)
    for gi, (npz, g) in enumerate(groups, 1):
        if g.depth_ref.nunique() != 1 or g.case_depth_m.nunique() != 1:
            checks["ambiguous_case"] += 1
            continue
        ref, case = float(g.depth_ref.iloc[0]), int(g.case_depth_m.iloc[0])
        P = load(Path(npz))
        cc, tips, alpha, sd = P["cc"], P["tips"].astype(int), P["alpha"], P["sd"]
        if len(alpha) != len(tips):
            checks["alpha_misaligned"] += 1
            continue
        if not np.all(sd[P["chan"].astype(int)] < 0):
            checks["sgndDist_sign_unexpected"] += 1
            continue
        xs = np.unique(np.round(cc[:, 0], 9))
        nx = len(xs)
        n = len(cc)
        up = tips + nx
        dn = tips - nx
        valid = (up < n) & (dn >= 0)
        outward_up = np.zeros(len(tips), dtype=bool)
        outward_up[valid] = sd[up[valid]] > sd[dn[valid]]
        direction = np.where(outward_up, -1, 1)      # up = toward smaller depth
        vert = (alpha >= DEG60) & valid
        key = (ref, n, nx)
        if key not in bound_cache:
            bound_cache[key] = row_boundaries(segs, ref, cc[:, 1])
        bz, bdn = bound_cache[key]
        tdepth = ref - cc[tips, 1]
        cls = classify(tdepth, direction, bz, bdn)
        pos = {int(t): i for i, t in enumerate(tips)}
        for i in np.flatnonzero(vert):
            tipdesc[(case, cls[i])] += 1
        for et in ("any", "infeasible"):
            cells = g.cell_id if et == "any" else g.loc[g.event_type == et, "cell_id"]
            idx = np.array([pos[c] for c in np.unique(cells.to_numpy().astype(int)) if c in pos], dtype=int)
            idx = idx[vert[idx]]
            if len(idx) == 0:
                continue
            obs = np.array([np.mean(cls[idx] == c) for c in CLASSES])
            sims = np.zeros((N_DRAWS, len(CLASSES)))
            for s in (-1, 1):
                f = idx[direction[idx] == s]
                pool = np.flatnonzero(vert & (direction == s))
                if len(f) == 0:
                    continue
                draws = cls[pool[rng.integers(0, len(pool), size=(N_DRAWS, len(f)))]]
                for j, c in enumerate(CLASSES):
                    sims[:, j] += (draws == c).sum(axis=1)
            sims /= len(idx)
            per_case[et][case].append(obs)
            null_case[et][case].append(sims)
            for c in cls[idx]:
                desc[et][c] += 1
            if et == "any":
                for i in idx:
                    k = int(np.argmin(np.abs(bz - tdepth[i]))) if len(bz) else -1
                    if k >= 0 and abs(bz[k] - 2012.0) < 0.3 and abs(bz[k] - tdepth[i]) <= WINDOW_M:
                        near2012[("up" if direction[i] < 0 else "down", cls[i])] += 1
        if gi % 500 == 0:
            print(f"  {gi}/{groups.ngroups} parents ({time.perf_counter() - t0:.0f} s)", flush=True)

    results = {}
    for et in ("any", "infeasible"):
        cases = sorted(per_case[et])
        obs_case = np.vstack([np.mean(per_case[et][c], axis=0) for c in cases])
        null_c = np.stack([np.mean(null_case[et][c], axis=0) for c in cases])   # (cases, draws, classes)
        t_obs = obs_case.mean(axis=0)
        t_null = null_c.mean(axis=0)                                            # (draws, classes)
        res = {"n_cases": len(cases), "n_parents": int(sum(len(per_case[et][c]) for c in cases))}
        for j, c in enumerate(CLASSES):
            lo = float(np.mean(t_null[:, j] <= t_obs[j]))
            hi = float(np.mean(t_null[:, j] >= t_obs[j]))
            res[c] = {"failure_share": round(float(t_obs[j]), 4),
                      "expected_share": round(float(t_null[:, j].mean()), 4),
                      "ratio": round(float(t_obs[j] / t_null[:, j].mean()), 3) if t_null[:, j].mean() > 0 else None,
                      "p_two_sided": round(min(1.0, 2 * min(lo, hi)), 5),
                      "cases_enriched": int(np.sum(obs_case[:, j] > null_c[:, :, j].mean(axis=1)))}
        res["cells_by_class"] = dict(desc[et])
        results[et] = res
    tip_share = collections.Counter()
    for (c, k), v in tipdesc.items():
        tip_share[k] += v
    total = sum(tip_share.values())
    summary = {"seed": SEED, "n_draws": N_DRAWS, "window_m": WINDOW_M, "p_floor": 2.0 / N_DRAWS,
               "parent_checks_skipped": dict(checks),
               "vertical_tip_class_share_all_parents": {k: round(v / total, 4) for k, v in tip_share.items()},
               "results": results,
               "near_2012_failures_by_direction_and_class": {f"{a}|{b}": v for (a, b), v in near2012.items()}}
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "interface_side_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    with io.open(a.out_dir / "interface_side_table.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["events", "class", "failure_share", "expected_share", "ratio", "p_two_sided", "cases_enriched", "n_cases"])
        for et, res in results.items():
            for c in CLASSES:
                r = res[c]
                w.writerow([et, c, r["failure_share"], r["expected_share"], r["ratio"], r["p_two_sided"], r["cases_enriched"], res["n_cases"]])
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
