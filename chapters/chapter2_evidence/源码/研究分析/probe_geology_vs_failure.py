# -*- coding: utf-8 -*-
"""Read-only probe: do layer-table features separate finished from unfinished cases?

Inputs (read-only):
  inputs/regional_context_layers_150m.csv      frozen 57-layer table
  独立清单/逐深度注液时长与注液量_*.csv        per-depth accepted status

No PDE is executed. Output is a CSV + stdout summary.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

HALF_HEIGHT_M = 40.0  # default mesh y in [-40, 40]; overridden per case from the evidence run's config
HY_M = 0.5            # vertical cell-centre spacing


def run_half_height(evidence: str, depth: float) -> Tuple[float, str]:
    """Vertical half-height of the domain actually used by the evidence run.

    Walks up from the evidence NPZ to the first config.json whose depth reference
    equals the case depth. Domain-extended continuations (e.g. z1989, z1992 with
    ny = 221, y in [-55, 55]) differ from the frozen t120 configs (y in [-40, 40]).
    """
    if evidence:
        for parent in list(Path(evidence).parents)[:5]:
            cfg_path = parent / "config.json"
            if not cfg_path.is_file():
                continue
            mesh = json.loads(cfg_path.read_text(encoding="utf-8")).get("mesh", {})
            ref = float(mesh.get("depth_reference_m", depth))
            if abs(ref - depth) > 1e-9:
                continue
            if "y_bounds_m" in mesh:
                lo, hi = (float(v) for v in mesh["y_bounds_m"])
                return 0.5 * (hi - lo), str(cfg_path)
            if "half_height_m" in mesh:
                return float(mesh["half_height_m"]), str(cfg_path)
    return HALF_HEIGHT_M, "default"


@dataclass(frozen=True)
class Layer:
    top_m: float
    bottom_m: float
    shmin_pa: float
    cl: float
    is_coal: bool
    name: str


def load_layers(path: Path) -> List[Layer]:
    rows = list(csv.DictReader(io.open(path, encoding="utf-8-sig")))
    out = []
    for r in rows:
        out.append(Layer(
            top_m=float(r["z_top_m"]),
            bottom_m=float(r["z_bottom_m"]),
            shmin_pa=float(r["shmin_MPa"]) * 1e6,
            cl=float(r["C_L_m_sqrts"]),
            is_coal=r["is_target_coal"].strip() == "1",
            name=r["display_id"],
        ))
    return sorted(out, key=lambda l: l.top_m)


def merge_segments(layers: List[Layer]) -> List[Tuple[float, float, float, float]]:
    """Merge adjacent layers that are identical in (shmin, C_L) as the solver sees them."""
    segs: List[List[float]] = []
    for l in layers:
        if segs and abs(segs[-1][2] - l.shmin_pa) < 1.0 and abs(segs[-1][3] - l.cl) < 1e-18:
            segs[-1][1] = l.bottom_m
        else:
            segs.append([l.top_m, l.bottom_m, l.shmin_pa, l.cl])
    return [tuple(s) for s in segs]


def window_features(segs, layers, depth_m: float, half_m: float = HALF_HEIGHT_M) -> Dict[str, float]:
    top = depth_m - half_m
    bot = depth_m + half_m
    tbl_top, tbl_bot = layers[0].top_m, layers[-1].bottom_m

    inside = [s for s in segs if s[1] > top and s[0] < bot]
    jumps = []
    for a, b in zip(inside, inside[1:]):
        jumps.append(abs(b[2] - a[2]))
    thin = [s[1] - s[0] for s in inside]
    coal_overlap = 0.0
    for l in layers:
        if l.is_coal:
            coal_overlap += max(0.0, min(l.bottom_m, bot) - max(l.top_m, top))
    extrap = max(0.0, tbl_top - top) + max(0.0, bot - tbl_bot)

    # thin layers that the 0.5 m cell-centre grid can miss entirely
    unresolved = sum(1 for s in inside if (s[1] - s[0]) < HY_M)
    return {
        "n_segments_in_window": float(len(inside)),
        "n_interfaces_in_window": float(max(0, len(inside) - 1)),
        "max_stress_jump_MPa": (max(jumps) / 1e6) if jumps else 0.0,
        "sum_stress_jump_MPa": (sum(jumps) / 1e6) if jumps else 0.0,
        "min_segment_thickness_m": min(thin) if thin else 0.0,
        "n_segments_thinner_than_hy": float(unresolved),
        "coal_overlap_m": coal_overlap,
        "extrapolated_window_m": extrap,
        "extrapolated_fraction": extrap / (2 * half_m),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", required=True, type=Path)
    ap.add_argument("--status", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()

    layers = load_layers(a.layers)
    segs = merge_segments(layers)
    rows = list(csv.DictReader(io.open(a.status, encoding="utf-8-sig")))

    recs = []
    for r in rows:
        depth = float(r["depth_m"])
        added = float(r["added_injection_m3"])
        half, half_src = run_half_height(r.get("evidence", ""), depth)
        f = window_features(segs, layers, depth, half)
        f.update({
            "depth_m": depth,
            "window_half_height_m": half,
            "window_source": half_src,
            "added_injection_m3": added,
            "accepted_elapsed_s": float(r["accepted_elapsed_s"]),
            "reached_target": int(abs(added - 3.6) < 1e-6),
            "failure_category": r["original_failure_category"] or "none",
        })
        recs.append(f)

    cols = ["depth_m", "reached_target", "failure_category", "added_injection_m3",
            "accepted_elapsed_s", "window_half_height_m", "window_source",
            "n_segments_in_window", "n_interfaces_in_window",
            "max_stress_jump_MPa", "sum_stress_jump_MPa", "min_segment_thickness_m",
            "n_segments_thinner_than_hy", "coal_overlap_m", "extrapolated_window_m",
            "extrapolated_fraction"]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with io.open(a.out, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for rec in recs:
            w.writerow({c: rec[c] for c in cols})

    done = [r for r in recs if r["reached_target"]]
    undone = [r for r in recs if not r["reached_target"]]

    def mean(rs, k):
        return sum(r[k] for r in rs) / len(rs) if rs else float("nan")

    summary = {"n_total": len(recs), "n_reached": len(done), "n_unfinished": len(undone)}
    for k in ["n_interfaces_in_window", "sum_stress_jump_MPa", "max_stress_jump_MPa",
              "n_segments_thinner_than_hy", "coal_overlap_m", "extrapolated_fraction"]:
        summary[k] = {"reached_mean": round(mean(done, k), 4),
                      "unfinished_mean": round(mean(undone, k), 4)}
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print()
    print("depth reached cat  n_iface  sum_jump  n_thin  coal_m  extrap_frac")
    for r in sorted(recs, key=lambda x: x["depth_m"]):
        print("%6.0f %d %-18s %5.0f %9.2f %6.0f %7.2f %7.3f" % (
            r["depth_m"], r["reached_target"], r["failure_category"],
            r["n_interfaces_in_window"], r["sum_stress_jump_MPa"],
            r["n_segments_thinner_than_hy"], r["coal_overlap_m"],
            r["extrapolated_fraction"]))
    print()
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
