# -*- coding: utf-8 -*-
"""Read-only test v2: are curated failure cells closer to stress interfaces than
the other tip cells of the same accepted parent state?

Changes from v1 (failure_cell_interface_test.py):
  * Cell ids come from a hand-curated CSV (inputs/failure_cells_curated.csv),
    not from a regex over the case-card text.
  * The null is built by resampling the parent's own tip cells, so ties on the
    0.5 m grid and the per-case tip-distance distribution are respected.
  * Two nulls bracket within-case clustering of adjacent failure cells:
      k = 1    one draw per case (treats each case as a single cluster; conservative)
      k = k_c  k_c independent draws per case (treats cells as independent; liberal)
  * Two interface definitions:
      table    the 24 internal boundaries of the 25 merged (shmin, C_L) segments
      sampled  mid-points between adjacent cell-centre rows whose sampled segment differs
  * Leave-one-barrier-out checks for the 2028.0-2028.5 m barrier and the C15 limestone.

Statistic per case: median over its cells of the distance percentile among parent
tips (0 = closer to an interface than every tip). Test statistic: mean over cases.

No PDE is executed and no input file is modified.

Usage (sr311 env):
  python -I failure_cell_interface_test_v2.py --curated <csv> --layers <csv> --out-dir <dir>
"""
from __future__ import annotations

import argparse
import bisect
import csv
import io
import json
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

N_DRAWS = 100_000
SEED = 20261104
BARRIER_14 = (2028.0, 2028.5)
C15_TOP = 2072.0


def merged_segments(layer_csv: Path) -> List[List[float]]:
    rows = list(csv.DictReader(io.open(layer_csv, encoding="utf-8-sig")))
    layers = sorted((float(r["z_top_m"]), float(r["z_bottom_m"]),
                     float(r["shmin_MPa"]), float(r["C_L_m_sqrts"])) for r in rows)
    segs: List[List[float]] = []
    for top, bot, s, c in layers:
        if segs and abs(segs[-1][2] - s) < 1e-12 and abs(segs[-1][3] - c) < 1e-20:
            segs[-1][1] = bot
        else:
            segs.append([top, bot, s, c])
    return segs


def table_interfaces(segs: List[List[float]]) -> np.ndarray:
    return np.array([segs[k][1] for k in range(len(segs) - 1)])


def sampled_interfaces(segs: List[List[float]], ref: float, centres_y: np.ndarray) -> np.ndarray:
    """Row boundaries where the solver's cell-centre lookup changes segment."""
    tops = [s[0] for s in segs]
    rows = np.unique(np.round(ref - centres_y, 6))
    idx = [bisect.bisect_right(tops, d) - 1 for d in rows]
    out = [0.5 * (rows[i] + rows[i + 1]) for i in range(len(rows) - 1)
           if idx[i] != idx[i + 1] and 0 <= idx[i] < len(segs) and 0 <= idx[i + 1] < len(segs)]
    return np.array(out)


def nearest_dist(depth: np.ndarray, iface: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    diff = np.abs(depth[:, None] - iface[None, :])
    k = np.argmin(diff, axis=1)
    return diff[np.arange(len(depth)), k], iface[k]


def percentile(values: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Mid-rank percentile of each value within ref (0 = smallest)."""
    ref = np.sort(ref)
    lo = np.searchsorted(ref, values, side="left")
    hi = np.searchsorted(ref, values, side="right")
    return (lo + 0.5 * (hi - lo)) / len(ref)


def load_parent(npz: Path) -> Tuple[np.ndarray, np.ndarray]:
    schema = json.loads(npz.with_name(npz.stem + "_schema.json").read_text(encoding="utf-8"))
    attrs = schema["attributes"]
    with np.load(npz, allow_pickle=False) as z:
        centres = np.array(z[attrs["mesh"]["attributes"]["CenterCoor"]["key"]])
        tips = np.array(z[attrs["EltTip"]["key"]]).astype(int)
    return centres, tips


def depth_reference(npz: Path, case_depth: float) -> float:
    """mesh.depth_reference_m from the nearest config.json, required to equal the case depth."""
    for parent in list(npz.parents)[:5]:
        cfg_path = parent / "config.json"
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            ref = float(cfg.get("mesh", {}).get("depth_reference_m", cfg.get("injection_depth_m", "nan")))
            if math.isclose(ref, case_depth):
                return ref
    return case_depth


def poisson_binomial_tail(p: Sequence[float], k: int) -> float:
    """P(X >= k) for a sum of independent Bernoulli(p_i)."""
    dist = np.zeros(len(p) + 1)
    dist[0] = 1.0
    for pi in p:
        dist[1:] = dist[1:] * (1 - pi) + dist[:-1] * pi
        dist[0] *= (1 - pi)
    return float(dist[k:].sum())


def run_test(cases: Dict[str, dict], key: str, rng: np.random.Generator, k_mode: str) -> dict:
    names = sorted(cases)
    obs_med = []
    null_meds = []
    p_below = []
    for name in names:
        c = cases[name]
        tip_pct = percentile(c["tip_dist_" + key], c["tip_dist_" + key])
        cell_pct = percentile(c["cell_dist_" + key], c["tip_dist_" + key])
        obs_med.append(float(np.median(cell_pct)))
        k = 1 if k_mode == "k1" else len(cell_pct)
        draws = rng.integers(0, len(tip_pct), size=(N_DRAWS, k))
        meds = np.median(tip_pct[draws], axis=1)
        null_meds.append(meds)
        p_below.append(float(np.mean(meds < 0.5)))
    obs_t = float(np.mean(obs_med))
    null_t = np.mean(np.vstack(null_meds), axis=0)
    p_lower = float(np.mean(null_t <= obs_t))
    n_below = int(sum(m < 0.5 for m in obs_med))
    return {
        "n_cases": len(names),
        "observed_mean_case_median_pct": round(obs_t, 4),
        "null_mean": round(float(null_t.mean()), 4),
        "permutation_p_one_sided": round(p_lower, 5),
        "permutation_p_two_sided": round(min(1.0, 2 * p_lower), 5),
        "cases_median_below_0.5": n_below,
        "null_expected_below_0.5": round(sum(p_below), 2),
        "poisson_binomial_p_one_sided": round(poisson_binomial_tail(p_below, n_below), 5),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--curated", required=True, type=Path)
    ap.add_argument("--candidates", required=True, type=Path,
                    help="failure_cell_candidates_all.csv, used only for the parent NPZ path")
    ap.add_argument("--layers", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--tiers", default="A")
    a = ap.parse_args()

    segs = merged_segments(a.layers)
    t_iface = table_interfaces(segs)
    curated = [r for r in csv.DictReader(io.open(a.curated, encoding="utf-8-sig"))
               if r["tier"] in set(a.tiers)]
    parent_of = {r["case"]: r["parent_npz"] for r in
                 csv.DictReader(io.open(a.candidates, encoding="utf-8-sig"))}

    cases: Dict[str, dict] = {}
    cell_rows = []
    for name in sorted({r["case"] for r in curated}):
        npz = Path(parent_of[name])
        centres, tips = load_parent(npz)
        ref = depth_reference(npz, float(name.rstrip("m")))
        s_iface = sampled_interfaces(segs, ref, centres[:, 1])
        ids = np.array([int(r["cell_id"]) for r in curated if r["case"] == name])
        mech = [r["mechanism"] for r in curated if r["case"] == name]
        cell_depth = ref - centres[ids, 1]
        tip_depth = ref - centres[tips, 1]
        entry = {}
        for key, iface in (("table", t_iface), ("sampled", s_iface)):
            entry["cell_dist_" + key], near = nearest_dist(cell_depth, iface)
            entry["tip_dist_" + key], tip_near = nearest_dist(tip_depth, iface)
            if key == "table":
                entry["nearest_table"] = near
                entry["tip_nearest_table"] = tip_near
        entry["ids"] = ids
        cases[name] = entry
        pct_t = percentile(entry["cell_dist_table"], entry["tip_dist_table"])
        pct_s = percentile(entry["cell_dist_sampled"], entry["tip_dist_sampled"])
        for i, cid in enumerate(ids):
            cell_rows.append({
                "case": name, "cell_id": int(cid), "mechanism": mech[i],
                "x_m": float(centres[cid, 0]), "depth_m": round(float(cell_depth[i]), 3),
                "dist_table_m": round(float(entry["cell_dist_table"][i]), 3),
                "nearest_table_interface_m": float(entry["nearest_table"][i]),
                "pct_table": round(float(pct_t[i]), 3),
                "dist_sampled_m": round(float(entry["cell_dist_sampled"][i]), 3),
                "pct_sampled": round(float(pct_s[i]), 3),
                "is_parent_tip": int(cid in set(tips.tolist())),
                "n_parent_tips": int(len(tips)),
            })

    def subset(drop) -> Dict[str, dict]:
        """Drop failure cells AND reference tips whose nearest table interface matches `drop`.

        Conditioning both sides on the same rule keeps the comparison symmetric:
        the question becomes whether the remaining failure cells are still closer
        to the remaining interfaces than the remaining tips are.
        """
        out = {}
        for name, e in cases.items():
            keep_c = np.array([not drop(z) for z in e["nearest_table"]])
            keep_t = np.array([not drop(z) for z in e["tip_nearest_table"]])
            if keep_c.sum() == 0 or keep_t.sum() == 0:
                continue
            new = dict(e)
            for k in ("cell_dist_table", "cell_dist_sampled", "ids", "nearest_table"):
                new[k] = e[k][keep_c]
            for k in ("tip_dist_table", "tip_dist_sampled", "tip_nearest_table"):
                new[k] = e[k][keep_t]
            out[name] = new
        return out

    variants = {
        "all": cases,
        "drop_barrier14": subset(lambda z: z in BARRIER_14),
        "drop_C15": subset(lambda z: math.isclose(z, C15_TOP)),
        "drop_both": subset(lambda z: z in BARRIER_14 or math.isclose(z, C15_TOP)),
    }
    results = {}
    rng = np.random.default_rng(SEED)
    for vname, vcases in variants.items():
        for key in ("table", "sampled"):
            for k_mode in ("k1", "kc"):
                results[f"{vname}|{key}|{k_mode}"] = run_test(vcases, key, rng, k_mode)

    a.out_dir.mkdir(parents=True, exist_ok=True)
    with io.open(a.out_dir / "failure_cell_interface_test_v2_cells.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cell_rows[0].keys()))
        w.writeheader()
        w.writerows(cell_rows)
    summary = {
        "tiers": a.tiers, "n_cells": len(cell_rows), "n_cases": len(cases),
        "cells_within_0.5m_table": int(sum(r["dist_table_m"] <= 0.5 for r in cell_rows)),
        "cells_within_1.0m_table": int(sum(r["dist_table_m"] <= 1.0 for r in cell_rows)),
        "cells_by_nearest_interface": {str(z): int(sum(r["nearest_table_interface_m"] == z for r in cell_rows))
                                       for z in sorted({r["nearest_table_interface_m"] for r in cell_rows})},
        "n_draws": N_DRAWS, "seed": SEED, "tests": results,
    }
    (a.out_dir / f"failure_cell_interface_test_v2_summary_tier{a.tiers}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "tests"}, ensure_ascii=False, indent=1))
    print()
    print("%-34s %6s %8s %8s %9s %6s %7s %8s" % ("variant|interface|null", "cases", "obs", "null", "p_perm2", "below", "E_below", "p_PB1"))
    for k, r in results.items():
        print("%-34s %6d %8.3f %8.3f %9.4f %6d %7.2f %8.4f" % (
            k, r["n_cases"], r["observed_mean_case_median_pct"], r["null_mean"],
            r["permutation_p_two_sided"], r["cases_median_below_0.5"],
            r["null_expected_below_0.5"], r["poisson_binomial_p_one_sided"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
