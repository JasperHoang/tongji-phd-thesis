"""Fill fraction of failing tip cells versus all tips of the same parent (research plan 1.2, read-only).

Question raised by notes 核查 23: is the failing row at 2058 m 14750 (old FillF = 1.4e-9)
typical, i.e. do supply-infeasible / negative-pressure cells sit in nearly empty tip cells?
For every exact-matched parent group (case, old time) in events.parquet, each failing cell
that is a tip of the parent gets the percentile of its FillF among that parent's tips.
Inference is at the case level (mean percentile per case; sign test against 0.5), as in
interface_tests_v2.py. Read-only; writes outputs/failure_fillf/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RESEARCH = Path(__file__).resolve().parents[1]
THRESHOLDS = (1e-6, 1e-3, 1e-2)


def parent_tips(npz: Path) -> tuple[np.ndarray, np.ndarray]:
    schema = json.loads(npz.with_name(npz.stem + "_schema.json").read_text(encoding="utf-8"))
    attributes = schema["attributes"]
    with np.load(npz, allow_pickle=False) as z:
        tips = np.array(z[attributes["EltTip"]["key"]]).astype(int)
        fill = np.array(z[attributes["FillF"]["key"]], dtype=float)
    if len(tips) != len(fill):
        raise ValueError(f"EltTip and FillF differ in length: {npz}")
    return tips, fill


def percentile(value: float, sample: np.ndarray) -> float:
    """Mid-rank percentile, so ties (e.g. many FillF = 1) count half."""
    return float((np.sum(sample < value) + 0.5 * np.sum(sample == value)) / len(sample))


def build(events: Path) -> pd.DataFrame:
    df = pd.read_parquet(events)
    d = df[(df.parent_match == "exact") & df.cell_in_mesh & df.event_type.isin(["infeasible", "new_negative"])]
    d = d.assign(parent_npz=d.parent_npz.astype(str))
    rows = []
    for (case, t), g in d.groupby(["case_depth_m", "old_time_s"], observed=True):
        npz = Path(sorted(g.parent_npz.unique())[0])
        tips, fill = parent_tips(npz)
        position = {int(c): i for i, c in enumerate(tips)}
        for et, cells in g.groupby("event_type", observed=True)["cell_id"]:
            for cell in np.unique(cells.to_numpy().astype(int)):
                i = position.get(int(cell))
                rows.append({"case": float(case), "old_time_s": float(t), "event_type": str(et), "cell": int(cell),
                             "is_tip": i is not None, "fill": float(fill[i]) if i is not None else np.nan,
                             "percentile": percentile(fill[i], fill) if i is not None else np.nan,
                             "parent_tips": int(len(tips)),
                             **{f"parent_share_below_{x:g}": float(np.mean(fill < x)) for x in THRESHOLDS}})
    return pd.DataFrame(rows)


def summarize(cells: pd.DataFrame) -> dict:
    out = {}
    for et in ("any", "infeasible", "new_negative"):
        sub = cells if et == "any" else cells[cells.event_type == et]
        sub = sub.drop_duplicates(["case", "old_time_s", "cell"]) if et == "any" else sub
        tip = sub[sub.is_tip]
        by_case = tip.groupby("case")["percentile"].mean()
        below = int(np.sum(by_case < 0.5))
        above = int(np.sum(by_case > 0.5))
        p = float(stats.binomtest(below, below + above, 0.5).pvalue) if below + above else None
        out[et] = {"parent_cell_pairs": int(len(sub)), "tip_pairs": int(len(tip)),
                   "share_of_failures_in_tip_cells": float(sub.is_tip.mean()) if len(sub) else None,
                   "cases": int(len(by_case)), "cases_mean_percentile_below_half": below,
                   "cases_mean_percentile_above_half": above, "sign_test_p_two_sided": p,
                   "median_case_mean_percentile": float(by_case.median()) if len(by_case) else None,
                   "failing_tip_fill_quantiles": {q: float(tip.fill.quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)}
                   if len(tip) else None,
                   **{f"failing_tips_fill_below_{x:g}": float(np.mean(tip.fill < x)) if len(tip) else None
                      for x in THRESHOLDS},
                   **{f"parent_tips_fill_below_{x:g}_mean": float(tip[f"parent_share_below_{x:g}"].mean())
                      if len(tip) else None for x in THRESHOLDS},
                   "per_case_mean_percentile": {f"{c:g}": round(float(v), 4) for c, v in by_case.items()}}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--events", type=Path, default=RESEARCH / "events/events.parquet")
    parser.add_argument("--output", type=Path, default=RESEARCH / "outputs/failure_fillf")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cells = build(args.events)
    cells.to_csv(args.output / "failure_cells_fillf.csv", index=False, encoding="utf-8")
    summary = summarize(cells)
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_case_mean_percentile"}
                      for k, v in summary.items()}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
