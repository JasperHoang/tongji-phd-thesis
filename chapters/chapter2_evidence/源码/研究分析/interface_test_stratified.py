# -*- coding: utf-8 -*-
"""Read-only: does the interface-proximity signal survive stratifying by tip
orientation and tip velocity? (phase 1.1 confound check)

Confound: tips on the upper and lower front (front normal close to vertical) press
against layers and so sit near interfaces whatever the solver does; slow or arrested
tips sit at barriers too. If failures concentrate on such tips, an unstratified test
shows "failures closer to interfaces" even without any interface-specific effect.

Per parent state the tip set is split into strata, and each failure cell's distance
percentile is computed only among parent tips of its own stratum:
    orient   alpha (front-normal angle, 0 = lateral, pi/2 = vertical) in
             lateral < 30 deg <= oblique < 60 deg <= vertical
    vel      within-parent velocity terciles of parent v
    orient_vel  3 x 3 strata
Strata with fewer than MIN_STRATUM tips are dropped; failure cells that are not
parent tips are dropped (their alpha and v are undefined).

Null: each failure cell is replaced by a tip drawn from its own stratum
(k = 1: one random failure cell per parent per draw; k = k_c: all of them).
Aggregation is identical to interface_test_events.py: median within parent,
mean over parents of a case, mean over cases.

Also reported, descriptive: share of failure cells in each orientation class versus
share of tips, and the velocity percentile of failure cells among parent tips.

No PDE is executed and no input file is modified.

Usage (sr311 env):
  python -I interface_test_stratified.py --events-dir <dir> --layers <csv> --out-dir <dir>
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from failure_cell_interface_test_v2 import merged_segments, nearest_dist, percentile, table_interfaces  # noqa: E402

SEED = 20261104
N_DRAWS = 10_000
MIN_STRATUM = 3
DEG30, DEG60 = np.radians(30.0), np.radians(60.0)


def load_parent_full(npz: Path):
    schema = json.loads(npz.with_name(npz.stem + "_schema.json").read_text(encoding="utf-8"))
    attrs = schema["attributes"]
    need = ("EltTip", "alpha", "v")
    if any(k not in attrs or "key" not in attrs[k] for k in need):
        return None
    with np.load(npz, allow_pickle=False) as z:
        centres = np.array(z[attrs["mesh"]["attributes"]["CenterCoor"]["key"]])
        tips = np.array(z[attrs["EltTip"]["key"]]).astype(int)
        alpha = np.array(z[attrs["alpha"]["key"]], dtype=float)
        v = np.array(z[attrs["v"]["key"]], dtype=float)
    if not (len(tips) == len(alpha) == len(v)):
        return None
    return centres, tips, alpha, v


def orient_class(alpha: np.ndarray) -> np.ndarray:
    return np.where(alpha < DEG30, 0, np.where(alpha < DEG60, 1, 2))


def vel_class(v: np.ndarray) -> np.ndarray:
    ranks = pd.Series(v).rank(method="average").to_numpy()
    q = ranks / len(v)
    return np.where(q <= 1 / 3, 0, np.where(q <= 2 / 3, 1, 2))


def build(events_dir: Path, iface: np.ndarray) -> List[dict]:
    df = pd.read_parquet(events_dir / "events.parquet")
    files = pd.read_csv(events_dir / "log_files.csv", encoding="utf-8-sig").set_index("file_id")
    d = df[(df.parent_match == "exact") & df.cell_in_mesh & df.event_type.isin(["infeasible", "new_negative"])]
    d = d.assign(depth_ref=files.loc[d.file_id, "depth_reference_m"].to_numpy())
    out, skipped = [], collections.Counter()
    t0 = time.perf_counter()
    groups = d.groupby("parent_npz", observed=True)
    for i, (npz, g) in enumerate(groups, 1):
        if g.depth_ref.nunique() != 1 or g.case_depth_m.nunique() != 1:
            skipped["ambiguous_case"] += 1
            continue
        loaded = load_parent_full(Path(npz))
        if loaded is None:
            skipped["no_alpha_or_v"] += 1
            continue
        centres, tips, alpha, v = loaded
        ref = float(g.depth_ref.iloc[0])
        tip_dist, _ = nearest_dist(ref - centres[tips, 1], iface)
        pos = {int(t): k for k, t in enumerate(tips)}
        rec = {"parent": npz, "case": int(g.case_depth_m.iloc[0]), "tip_dist": tip_dist,
               "orient": orient_class(alpha), "vel": vel_class(v), "v": v}
        rec["orient_vel"] = rec["orient"] * 3 + rec["vel"]
        for et in ("any", "infeasible"):
            cells = g.cell_id if et == "any" else g.loc[g.event_type == et, "cell_id"]
            cells = np.unique(cells.to_numpy().astype(int))
            idx = np.array([pos[c] for c in cells if c in pos], dtype=int)
            rec[f"n_nontip_{et}"] = int(len(cells) - len(idx))
            if len(idx):
                rec[f"fidx_{et}"] = idx
        out.append(rec)
        if i % 500 == 0:
            print(f"  loaded {i}/{groups.ngroups} ({time.perf_counter() - t0:.0f} s)", flush=True)
    print("skipped parents:", dict(skipped), flush=True)
    return out


def run(parents: List[dict], et: str, stratum: str, k_mode: str, rng: np.random.Generator,
        only_class: int | None = None) -> dict:
    case_obs: Dict[int, List[float]] = collections.defaultdict(list)
    case_null: Dict[int, np.ndarray] = {}
    case_n: Dict[int, int] = collections.Counter()
    n_cells = 0
    for p in parents:
        fidx = p.get(f"fidx_{et}")
        if fidx is None:
            continue
        lab = p[stratum] if stratum != "none" else np.zeros(len(p["tip_dist"]), dtype=int)
        if only_class is not None:
            fidx = fidx[lab[fidx] == only_class]
        pct_by_class, dist_by_class = {}, {}
        for c in np.unique(lab):
            members = np.flatnonzero(lab == c)
            if len(members) >= MIN_STRATUM:
                dist_by_class[c] = p["tip_dist"][members]
                pct_by_class[c] = percentile(dist_by_class[c], dist_by_class[c])
        keep = np.array([lab[f] in pct_by_class for f in fidx], dtype=bool)
        fidx = fidx[keep]
        if len(fidx) == 0:
            continue
        cls = lab[fidx]
        obs_pct = np.array([percentile(p["tip_dist"][[f]], dist_by_class[c])[0] for f, c in zip(fidx, cls)])
        obs = float(np.median(obs_pct))
        if k_mode == "k1":
            pick = cls[rng.integers(0, len(cls), size=N_DRAWS)]
            null = np.empty(N_DRAWS)
            for c in np.unique(pick):
                m = pick == c
                arr = pct_by_class[c]
                null[m] = arr[rng.integers(0, len(arr), size=int(m.sum()))]
        else:
            cols = np.empty((N_DRAWS, len(cls)))
            for j, c in enumerate(cls):
                arr = pct_by_class[c]
                cols[:, j] = arr[rng.integers(0, len(arr), size=N_DRAWS)]
            null = np.median(cols, axis=1)
        c_ = p["case"]
        case_obs[c_].append(obs)
        case_null[c_] = case_null.get(c_, 0) + null
        case_n[c_] += 1
        n_cells += len(fidx)
    if not case_obs:
        return {"n_cases": 0}
    cases = sorted(case_obs)
    obs_case = np.array([np.mean(case_obs[c]) for c in cases])
    null_case = np.vstack([case_null[c] / case_n[c] for c in cases])
    t_obs, t_null = float(obs_case.mean()), null_case.mean(axis=0)
    p_low, p_high = float(np.mean(t_null <= t_obs)), float(np.mean(t_null >= t_obs))
    return {"n_cases": len(cases), "n_parents": int(sum(case_n.values())), "n_cells": int(n_cells),
            "T_obs": round(t_obs, 4), "T_null_mean": round(float(t_null.mean()), 4),
            "p_two_sided": round(min(1.0, 2 * min(p_low, p_high)), 5),
            "p_floor": 2.0 / N_DRAWS,
            "direction": "closer" if t_obs < float(t_null.mean()) else "farther",
            "cases_below_null": int(np.sum(obs_case < float(t_null.mean())))}


def describe(parents: List[dict], et: str) -> dict:
    share_f, share_t, vel_pct = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
    nontip = 0
    for p in parents:
        fidx = p.get(f"fidx_{et}")
        nontip += p.get(f"n_nontip_{et}", 0)
        if fidx is None:
            continue
        c = p["case"]
        for k in (0, 1, 2):
            share_f[(c, k)].append(float(np.mean(p["orient"][fidx] == k)))
            share_t[(c, k)].append(float(np.mean(p["orient"] == k)))
        vel_pct[c].append(float(np.median(percentile(p["v"][fidx], p["v"]))))
    cases = sorted({c for c, _ in share_f})
    names = {0: "lateral", 1: "oblique", 2: "vertical"}
    out = {"n_cases": len(cases), "failure_cells_not_parent_tips": int(nontip)}
    for k, nm in names.items():
        f = np.mean([np.mean(share_f[(c, k)]) for c in cases])
        t = np.mean([np.mean(share_t[(c, k)]) for c in cases])
        out[f"share_{nm}_failures_vs_tips"] = [round(float(f), 4), round(float(t), 4)]
    vp = np.array([np.mean(vel_pct[c]) for c in cases])
    out["velocity_pct_of_failures_mean_case"] = round(float(vp.mean()), 4)
    out["cases_failures_slower_than_median_tip"] = int(np.sum(vp < 0.5))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events-dir", required=True, type=Path)
    ap.add_argument("--layers", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    a = ap.parse_args()
    iface = table_interfaces(merged_segments(a.layers))
    parents = build(a.events_dir, iface)
    print(f"parents with alpha and v: {len(parents)}; cases: {len({p['case'] for p in parents})}", flush=True)
    rng = np.random.default_rng(SEED)
    res: Dict[str, dict] = {}
    for et in ("any", "infeasible"):
        res[f"describe|{et}"] = describe(parents, et)
        print(f"describe|{et}", res[f"describe|{et}"], flush=True)
        for stratum in ("none", "orient", "vel", "orient_vel"):
            for k_mode in ("k1", "kc"):
                name = f"{et}|{stratum}|{k_mode}"
                res[name] = run(parents, et, stratum, k_mode, rng)
                print(name, res[name], flush=True)
        for cls, nm in ((2, "vertical_only"), (0, "lateral_only"), (1, "oblique_only")):
            name = f"{et}|{nm}|k1"
            res[name] = run(parents, et, "orient", "k1", rng, only_class=cls)
            print(name, res[name], flush=True)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "stratified_results.json").write_text(json.dumps(
        {"seed": SEED, "n_draws": N_DRAWS, "min_stratum": MIN_STRATUM, "n_parents": len(parents),
         "results": res}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", a.out_dir / "stratified_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
