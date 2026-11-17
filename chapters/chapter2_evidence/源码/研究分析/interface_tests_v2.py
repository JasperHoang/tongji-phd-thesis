# -*- coding: utf-8 -*-
"""Read-only interface tests, version 2 (phase 1.1), after the second code review.

Changes from interface_test_events.py, interface_test_stratified.py and
interface_side_test.py (their outputs are kept in outputs/interface_test_events/v1_parent_level_p/):

  1. Parent states are merged by (case, old_time_s). Duplicate NPZ copies of one state no
     longer count twice; their failure cells are united and the tip sets of all copies are
     checked for equality.
  2. Inference is at the case level. The same cell re-fails in many parent states of one
     case (9,248 (parent, cell) pairs but 975 distinct (case, cell)), so the parent-level
     permutation p overstates independence. It is still reported, labelled as such.
     Case-level tests:
        sign      exact binomial over cases: case statistic below vs above the median of
                  that case's own null distribution (ties dropped)
        wilcoxon  signed-rank test on (case statistic - case null mean)
        top3      share of the total excess carried by the three largest cases
  3. First-failure variant: each (case, cell) counts only at the first parent state in
     which it fails.
  4. Thinning check: the 3 m case sequence is split into three interleaved 9 m subsets.
  5. Side test: tips equidistant from two row boundaries ("tie") and tips whose up and down
     neighbours give no direction (sgndDist of both on the same side of zero, or not finite)
     are removed from both the failure set and the null pool.

No PDE is executed and no input file is modified.

Usage (sr311 env):
  python -I interface_tests_v2.py --events-dir <dir> --layers <csv> --out-dir <dir>
"""
from __future__ import annotations

import argparse
import collections
import csv
import io
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from failure_cell_interface_test_v2 import (merged_segments, nearest_dist, percentile,  # noqa: E402
                                            sampled_interfaces, table_interfaces)
from interface_side_test import row_boundaries  # noqa: E402
from interface_test_stratified import orient_class, vel_class  # noqa: E402

SEED = 20261105
N_MAIN = 20_000
N_SIDE = 10_000
WINDOW_M = 1.0
DEG60 = np.radians(60.0)
MIN_STRATUM = 3
SIDE_CLASSES = ("barrier_ahead", "drop_ahead", "in_after_rise", "in_after_drop", "none")
GROUPS = {
    "C15_top_2072": (2072.0,),
    "C15_both_2072_2074": (2072.0, 2074.0),
    "seg14_2028.0_2028.5": (2028.0, 2028.5),
    "C15_top_and_seg14": (2072.0, 2028.0, 2028.5),
}


# ----------------------------------------------------------------------------- statistics
def case_level_summary(cases: List[int], obs_case: np.ndarray, null_case: np.ndarray,
                       lower_is_effect: bool, n_parents: int, n_cells: int) -> dict:
    """obs_case: (C,), null_case: (C, N) draws of the same case statistic under H0."""
    t_obs = float(obs_case.mean())
    t_null = null_case.mean(axis=0)
    p_lo, p_hi = float(np.mean(t_null <= t_obs)), float(np.mean(t_null >= t_obs))
    null_med = np.median(null_case, axis=1)
    null_mean = null_case.mean(axis=1)
    below = int(np.sum(obs_case < null_med))
    above = int(np.sum(obs_case > null_med))
    n_eff = below + above
    effect_cases = below if lower_is_effect else above
    sign_p = float(binomtest(effect_cases, n_eff, 0.5).pvalue) if n_eff else None
    d = obs_case - null_mean
    try:
        wil_p = float(wilcoxon(d).pvalue) if np.any(d != 0) and len(d) >= 2 else None
    except ValueError:
        wil_p = None
    excess = (null_mean - obs_case) if lower_is_effect else (obs_case - null_mean)
    pos = np.sort(excess)[::-1]
    top3 = float(pos[:3].sum() / excess.sum()) if excess.sum() > 0 else None
    return {
        "n_cases": len(cases), "n_parents": int(n_parents), "n_cells": int(n_cells),
        "T_obs": round(t_obs, 4), "T_null_mean": round(float(t_null.mean()), 4),
        "direction": ("closer" if t_obs < t_null.mean() else "farther") if lower_is_effect
                     else ("enriched" if t_obs > t_null.mean() else "depleted"),
        "parent_level_p_two_sided_overstates_independence": round(min(1.0, 2 * min(p_lo, p_hi)), 6),
        "case_sign_effect_vs_against": [effect_cases, n_eff - effect_cases],
        "case_sign_ties": len(cases) - n_eff,
        "case_sign_p_two_sided": None if sign_p is None else round(sign_p, 6),
        "case_wilcoxon_p_two_sided": None if wil_p is None else round(wil_p, 6),
        "top3_cases_share_of_excess": None if top3 is None else round(top3, 3),
        "per_case": {int(c): [round(float(o), 4), round(float(m), 4)] for c, o, m in zip(cases, obs_case, null_mean)},
    }


class CaseAccumulator:
    def __init__(self):
        self.obs: Dict[int, List[float]] = collections.defaultdict(list)
        self.null_sum: Dict[int, np.ndarray] = {}
        self.n = collections.Counter()
        self.cells = 0

    def add(self, case: int, obs: float, null: np.ndarray, n_cells: int) -> None:
        self.obs[case].append(obs)
        self.null_sum[case] = self.null_sum.get(case, 0) + null
        self.n[case] += 1
        self.cells += n_cells

    def summary(self, lower_is_effect: bool = True) -> dict:
        if not self.obs:
            return {"n_cases": 0}
        cases = sorted(self.obs)
        obs_case = np.array([np.mean(self.obs[c]) for c in cases])
        null_case = np.vstack([self.null_sum[c] / self.n[c] for c in cases])
        return case_level_summary(cases, obs_case, null_case, lower_is_effect,
                                  sum(self.n.values()), self.cells)


# ----------------------------------------------------------------------------- data
def load_full(npz: Path) -> Optional[dict]:
    schema = json.loads(npz.with_name(npz.stem + "_schema.json").read_text(encoding="utf-8"))
    at = schema["attributes"]
    keys = {"cc": at["mesh"]["attributes"]["CenterCoor"]["key"], "tips": at["EltTip"]["key"],
            "alpha": at["alpha"]["key"], "v": at["v"]["key"], "sd": at["sgndDist"]["key"],
            "chan": at["EltChannel"]["key"]}
    with np.load(npz, allow_pickle=False) as z:
        out = {k: np.array(z[v]) for k, v in keys.items()}
    out["tips"] = out["tips"].astype(int)
    if not (len(out["tips"]) == len(out["alpha"]) == len(out["v"])):
        return None
    return out


def load_tips(npz: Path) -> np.ndarray:
    schema = json.loads(npz.with_name(npz.stem + "_schema.json").read_text(encoding="utf-8"))
    with np.load(npz, allow_pickle=False) as z:
        return np.array(z[schema["attributes"]["EltTip"]["key"]]).astype(int)


def classify_side(tip_depth, direction, bz, bdn) -> np.ndarray:
    out = np.full(len(tip_depth), "none", dtype=object)
    if len(bz) == 0:
        return out
    for i, (d, s) in enumerate(zip(tip_depth, direction)):
        rel = (bz - d) * s
        a = np.abs(rel)
        k = int(np.argmin(a))
        if a[k] > WINDOW_M:
            continue
        if int(np.sum(np.abs(a - a[k]) <= 1e-9)) > 1:
            out[i] = "tie"
            continue
        crossing = bdn[k] * s
        if rel[k] > 0:
            out[i] = "barrier_ahead" if crossing > 0 else "drop_ahead"
        else:
            out[i] = "in_after_rise" if crossing > 0 else "in_after_drop"
    return out


def build(events_dir: Path, segs) -> tuple[List[dict], dict]:
    df = pd.read_parquet(events_dir / "events.parquet")
    files = pd.read_csv(events_dir / "log_files.csv", encoding="utf-8-sig").set_index("file_id")
    d = df[(df.parent_match == "exact") & df.cell_in_mesh & df.event_type.isin(["infeasible", "new_negative"])]
    d = d.assign(depth_ref=files.loc[d.file_id, "depth_reference_m"].to_numpy(),
                 parent_npz=d.parent_npz.astype(str))
    t_iface = table_interfaces(segs)
    stats = collections.Counter()
    parents: List[dict] = []
    s_cache, b_cache = {}, {}
    groups = d.groupby(["case_depth_m", "old_time_s"], observed=True)
    t0 = time.perf_counter()
    for gi, ((case, t), g) in enumerate(groups, 1):
        if g.depth_ref.nunique() != 1:
            stats["skipped_ambiguous_depth_ref"] += 1
            continue
        npzs = sorted(g.parent_npz.unique())
        P = load_full(Path(npzs[0]))
        if P is None:
            stats["skipped_misaligned_arrays"] += 1
            continue
        if len(npzs) > 1:
            stats["merged_groups"] += 1
            stats["extra_npz_copies"] += len(npzs) - 1
            for other in npzs[1:]:
                if set(load_tips(Path(other)).tolist()) != set(P["tips"].tolist()):
                    stats["copy_tip_set_mismatch"] += 1
        ref = float(g.depth_ref.iloc[0])
        cc, tips = P["cc"], P["tips"]
        n = len(cc)
        nx = len(np.unique(np.round(cc[:, 0], 9)))
        key = (ref, n, nx)
        if key not in s_cache:
            s_cache[key] = sampled_interfaces(segs, ref, cc[:, 1])
            b_cache[key] = row_boundaries(segs, ref, cc[:, 1])
        tip_depth = ref - cc[tips, 1]
        rec = {"case": int(case), "time": float(t), "parent": npzs[0], "n_tips": int(len(tips))}
        rec["tip_dist_table"], rec["tip_near_table"] = nearest_dist(tip_depth, t_iface)
        rec["tip_dist_sampled"], _ = nearest_dist(tip_depth, s_cache[key])
        # orientation, velocity, direction, side class
        rec["orient"] = orient_class(P["alpha"])
        rec["vel"] = vel_class(P["v"])
        rec["orient_vel"] = rec["orient"] * 3 + rec["vel"]
        up, dn = tips + nx, tips - nx
        valid = (up < n) & (dn >= 0)
        sd_up = np.where(valid, P["sd"][np.clip(up, 0, n - 1)], np.nan)
        sd_dn = np.where(valid, P["sd"][np.clip(dn, 0, n - 1)], np.nan)
        finite = np.isfinite(sd_up) & np.isfinite(sd_dn)
        direction = np.where(sd_up > sd_dn, -1, 1)
        ambiguous = ~finite | (np.sign(sd_up) == np.sign(sd_dn))
        vert = (P["alpha"] >= DEG60) & valid
        side = classify_side(tip_depth, direction, *b_cache[key])
        rec["direction"] = direction
        rec["side"] = side
        rec["side_ok"] = vert & ~ambiguous & (side != "tie")
        stats["vertical_tips"] += int(vert.sum())
        stats["vertical_tips_tie"] += int((vert & (side == "tie")).sum())
        stats["vertical_tips_direction_ambiguous"] += int((vert & ambiguous).sum())
        pos = {int(x): i for i, x in enumerate(tips)}
        for et in ("any", "infeasible", "new_negative"):
            cells = g.cell_id if et == "any" else g.loc[g.event_type == et, "cell_id"]
            cells = np.unique(cells.to_numpy().astype(int))
            if len(cells) == 0:
                continue
            depth = ref - cc[cells, 1]
            rec[f"cells_{et}"] = cells
            rec[f"cell_dist_table_{et}"], rec[f"cell_near_table_{et}"] = nearest_dist(depth, t_iface)
            rec[f"cell_dist_sampled_{et}"], _ = nearest_dist(depth, s_cache[key])
            rec[f"fidx_{et}"] = np.array([pos[c] for c in cells if c in pos], dtype=int)
        parents.append(rec)
        if gi % 500 == 0:
            print(f"  built {gi}/{groups.ngroups} parent groups ({time.perf_counter() - t0:.0f} s)", flush=True)
    # first-failure subsets
    by_case = collections.defaultdict(list)
    for p in parents:
        by_case[p["case"]].append(p)
    for et in ("any", "infeasible"):
        n_first = 0
        for case, ps in by_case.items():
            seen = set()
            for p in sorted(ps, key=lambda q: q["time"]):
                if f"cells_{et}" not in p:
                    continue
                cells = p[f"cells_{et}"]
                mask = np.array([c not in seen for c in cells], dtype=bool)
                seen.update(cells.tolist())
                if mask.any():
                    p[f"cells_first_{et}"] = cells[mask]
                    for k in ("cell_dist_table", "cell_near_table", "cell_dist_sampled"):
                        p[f"{k}_first_{et}"] = p[f"{k}_{et}"][mask]
                    n_first += int(mask.sum())
        stats[f"first_failure_cells_{et}"] = n_first
    stats["parent_groups"] = len(parents)
    stats["cases"] = len(by_case)
    stats["distinct_case_cell_any"] = sum(len({c for p in ps if "cells_any" in p for c in p["cells_any"].tolist()})
                                          for ps in by_case.values())
    stats["parent_cell_pairs_any"] = sum(len(p["cells_any"]) for p in parents if "cells_any" in p)
    return parents, dict(stats)


# ----------------------------------------------------------------------------- tests
def dist_test(parents, et, iface, k_mode, n_draws, rng, keep=None, cases=None) -> dict:
    acc = CaseAccumulator()
    for p in parents:
        if (cases is not None and p["case"] not in cases) or f"cells_{et}" not in p:
            continue
        td = p[f"tip_dist_{iface}"]
        cd = p[f"cell_dist_{iface}_{et}"]
        if keep is not None:
            td = td[keep(p["tip_near_table"])]
            cd = cd[keep(p[f"cell_near_table_{et}"])]
        if len(td) < 2 or len(cd) == 0:
            continue
        obs = float(np.median(percentile(cd, td)))
        tip_pct = percentile(td, td)
        k = 1 if k_mode == "k1" else len(cd)
        draws = tip_pct[rng.integers(0, len(td), size=(n_draws, k))]
        null = np.median(draws, axis=1) if k > 1 else draws[:, 0]
        acc.add(p["case"], obs, null, len(cd))
    return acc.summary(lower_is_effect=True)


def strat_test(parents, et, stratum, k_mode, n_draws, rng, only_class=None) -> dict:
    acc = CaseAccumulator()
    for p in parents:
        fidx = p.get(f"fidx_{et}")
        if fidx is None or len(fidx) == 0:
            continue
        lab = p[stratum]
        if only_class is not None:
            fidx = fidx[lab[fidx] == only_class]
        pct_by, dist_by = {}, {}
        for c in np.unique(lab):
            members = np.flatnonzero(lab == c)
            if len(members) >= MIN_STRATUM:
                dist_by[c] = p["tip_dist_table"][members]
                pct_by[c] = percentile(dist_by[c], dist_by[c])
        fidx = fidx[np.array([lab[f] in pct_by for f in fidx], dtype=bool)] if len(fidx) else fidx
        if len(fidx) == 0:
            continue
        cls = lab[fidx]
        obs_pct = np.array([percentile(p["tip_dist_table"][[f]], dist_by[c])[0] for f, c in zip(fidx, cls)])
        obs = float(np.median(obs_pct))
        if k_mode == "k1":
            pick = cls[rng.integers(0, len(cls), size=n_draws)]
            null = np.empty(n_draws)
            for c in np.unique(pick):
                m = pick == c
                null[m] = pct_by[c][rng.integers(0, len(pct_by[c]), size=int(m.sum()))]
        else:
            cols = np.empty((n_draws, len(cls)))
            for j, c in enumerate(cls):
                cols[:, j] = pct_by[c][rng.integers(0, len(pct_by[c]), size=n_draws)]
            null = np.median(cols, axis=1)
        acc.add(p["case"], obs, null, len(fidx))
    return acc.summary(lower_is_effect=True)


def side_test(parents, et, n_draws, rng) -> dict:
    accs = {c: CaseAccumulator() for c in SIDE_CLASSES}
    excluded = collections.Counter()
    for p in parents:
        fidx = p.get(f"fidx_{et}")
        if fidx is None or len(fidx) == 0:
            continue
        ok = p["side_ok"]
        vert_fail = fidx[(p["alpha_vert"] if "alpha_vert" in p else p["orient"] == 2)[fidx]]
        excluded["failure_vertical_removed"] += int(np.sum(~ok[vert_fail]))
        idx = fidx[ok[fidx]]
        if len(idx) == 0:
            continue
        side, direction = p["side"], p["direction"]
        obs = np.array([np.mean(side[idx] == c) for c in SIDE_CLASSES])
        sims = np.zeros((n_draws, len(SIDE_CLASSES)))
        for s in (-1, 1):
            f = idx[direction[idx] == s]
            if len(f) == 0:
                continue
            pool = np.flatnonzero(ok & (direction == s))
            draws = side[pool[rng.integers(0, len(pool), size=(n_draws, len(f)))]]
            for j, c in enumerate(SIDE_CLASSES):
                sims[:, j] += (draws == c).sum(axis=1)
        sims /= len(idx)
        for j, c in enumerate(SIDE_CLASSES):
            accs[c].add(p["case"], float(obs[j]), sims[:, j], len(idx) if j == 0 else 0)
    out = {c: accs[c].summary(lower_is_effect=False) for c in SIDE_CLASSES}
    out["excluded"] = dict(excluded)
    return out


def flat(name: str, r: dict) -> dict:
    keys = ("n_cases", "n_parents", "n_cells", "T_obs", "T_null_mean", "direction",
            "parent_level_p_two_sided_overstates_independence", "case_sign_effect_vs_against",
            "case_sign_ties", "case_sign_p_two_sided", "case_wilcoxon_p_two_sided",
            "top3_cases_share_of_excess")
    row = {"test": name}
    row.update({k: (json.dumps(r.get(k)) if isinstance(r.get(k), list) else r.get(k)) for k in keys})
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events-dir", required=True, type=Path)
    ap.add_argument("--layers", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    a = ap.parse_args()
    segs = merged_segments(a.layers)
    t_iface = table_interfaces(segs)
    jumps = {float(segs[k][1]): abs(segs[k + 1][2] - segs[k][2]) for k in range(len(segs) - 1)}
    parents, counts = build(a.events_dir, segs)
    print("counts:", counts, flush=True)
    rng = np.random.default_rng(SEED)
    res: Dict[str, dict] = {}
    rows: List[dict] = []

    def record(name, r):
        res[name] = r
        rows.append(flat(name, r))
        print(name, {k: v for k, v in flat(name, r).items() if k != "test"}, flush=True)

    for et in ("any", "infeasible", "new_negative", "first_any", "first_infeasible"):
        for iface in ("table", "sampled"):
            for k_mode in ("k1", "kc"):
                if et.startswith("first") and iface == "sampled":
                    continue
                n = N_MAIN if k_mode == "k1" else N_SIDE
                record(f"dist|{et}|{iface}|{k_mode}", dist_test(parents, et, iface, k_mode, n, rng))
    all_cases = sorted({p["case"] for p in parents})
    for off in range(3):
        sub = {c for c in all_cases if ((c - 1950) // 3) % 3 == off}
        record(f"thin9m|offset{off}|any|table|k1", dist_test(parents, "any", "table", "k1", N_SIDE, rng, cases=sub))
    for gname, zs in GROUPS.items():
        drop = np.array(zs)
        record(f"drop|{gname}|any|table|k1",
               dist_test(parents, "any", "table", "k1", N_SIDE, rng, keep=lambda near, drop=drop: ~np.isin(near, drop)))
    loo_rows, cond_rows = [], []
    for z in t_iface:
        r_out = dist_test(parents, "any", "table", "k1", N_SIDE, rng, keep=lambda near, z=z: near != z)
        r_in = dist_test(parents, "any", "table", "k1", N_SIDE, rng, keep=lambda near, z=z: near == z)
        res[f"loo|{z}"], res[f"cond|{z}"] = r_out, r_in
        loo_rows.append({"interface_m": z, "jump_MPa": round(jumps[float(z)], 2), **flat("loo", r_out)})
        cond_rows.append({"interface_m": z, "jump_MPa": round(jumps[float(z)], 2), **flat("cond", r_in)})
        print(f"z={z}: loo sign={r_out.get('case_sign_effect_vs_against')} p={r_out.get('case_sign_p_two_sided')} | "
              f"cond n={r_in.get('n_cases')} sign={r_in.get('case_sign_effect_vs_against')} "
              f"p={r_in.get('case_sign_p_two_sided')}", flush=True)
    for et in ("any", "infeasible"):
        for stratum in ("orient", "vel", "orient_vel"):
            for k_mode in ("k1", "kc"):
                record(f"strat|{et}|{stratum}|{k_mode}", strat_test(parents, et, stratum, k_mode, N_SIDE, rng))
        for cls, nm in ((2, "vertical_only"), (0, "lateral_only"), (1, "oblique_only")):
            record(f"strat|{et}|{nm}|k1", strat_test(parents, et, "orient", "k1", N_SIDE, rng, only_class=cls))
    side_rows = []
    for et in ("any", "infeasible"):
        sr = side_test(parents, et, N_SIDE, rng)
        res[f"side|{et}"] = sr
        for c in SIDE_CLASSES:
            side_rows.append({"events": et, "class": c, **flat("side", sr[c])})
            print(f"side|{et}|{c}", {k: v for k, v in flat('side', sr[c]).items() if k != 'test'}, flush=True)
        print(f"side|{et} excluded:", sr["excluded"], flush=True)

    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "results_v2.json").write_text(json.dumps(
        {"seed": SEED, "n_main": N_MAIN, "n_side": N_SIDE, "window_m": WINDOW_M,
         "counts": counts, "results": res}, ensure_ascii=False, indent=1), encoding="utf-8")
    for fname, table in (("tests_v2.csv", rows), ("leave_one_interface_out_v2.csv", loo_rows),
                         ("conditional_by_interface_v2.csv", cond_rows), ("side_v2.csv", side_rows)):
        with io.open(a.out_dir / fname, "w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(table[0].keys()))
            w.writeheader()
            w.writerows(table)
    print("wrote", a.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
