"""Batch A analysis (research plan 0.3, 1.3(a), 1.2). Read-only; writes batchA/analysis/.

Inputs: batchA/manifest.json, batchA/gate/*.json, batchA/compare/*.json (run
compare_batch_a.py first) and batchA/capture/<run_id>/ (supply systems saved by
supply_capture.py during the original code's own supply checks).

0.3: a parent passes if all three independent replays are identical on the criterion of
     2026-11-05; the plan requires >= 18 of 20 parents.
1.3(a): for each step-reduced first attempt, the replay's status next to the original
     ladder's status at the same step (when the ladder has that step) and whether the
     two are identical on the 0.3 criterion (logs, accepted states, history; is retry k
     equivalent to a direct attempt at that step?).
1.2: for each captured supply system with failing cells (new negative pressure or
     infeasible storage), every continuity row of a parent tip cell is decomposed as
     p_i = pbar_i - S_i/K_i (see decompose_saved_rows.py). Failing tips are ranked against
     the other tips of the same system on S_i (storage rate), K_i (mobility), the
     stress step dsigma_i = sigma_i - (K-weighted sigma of its neighbours), and the gap
     ratio g_i = (S_i/K_i)/pbar_i (g >= 1 means the row cannot keep p_i >= 0), and on the
     cell's own width w_i.
     Edge geometry (only for kernel families with the vendor flux, VENDOR_FLUX_FAMILIES,
     and only where F follows the vendor law F_ij = c_dir ((w_i + w_j)/2)^3, checked per
     system on the edges between fixed-width cells; the WetFlux operator of the wet
     families uses w/f with wet fractions that are not captured): edge widths
     w_e = (F_ij/c_dir)^(1/3) are taken from F itself, so they are the widths F was
     assembled with. min_edge_ratio = min_e w_e/w_i; faces_below_075 counts faces with
     w_e < 0.75 w_i; K_over_halfwidth_bound = K_i / sum_faces c_dir (w_i/2)^3, the
     c-weighted mean of (1 + w_j/w_i)^3 over the faces: 1 when every neighbour is closed,
     8 when every neighbour is as wide as the cell. A low value means no neighbour wider
     than the cell; it is dominated by the widest neighbour, and edge collapse is read
     from min_edge_ratio instead. Elsewhere these are NaN and the parent drops out of
     their tests. For free (solved_tip) cells the edge widths are those of the last
     assembly and w_i is the returned width.
     Width scaling (`width_scaling` in the summary): per system and role group, the slope
     of log10(S/K) on log10(w) over the cells with S, K, w > 0. For each failing cell the
     excess of log10(S/K) is split as dlog(S/K) = dlog(S/w) + dlog(w^3/K) - 2 dlog(w),
     against two references (see log_split): mean_* exact against the role group without
     new tips, median_* against the whole role group with the remainder in
     median_residual (vendor-flux systems only, where w^3/K is a mobility at the cell's
     own width). The split is a robustness check; the within-role percentiles are the
     primary evidence. w^3/K is not normalised for face count and direction;
     K_over_halfwidth_bound is.
     Comparison set: imposed tips of the current front, contact-bound cells and old tips,
     minus pressure-limited cells (their rows are pressure equations). `solved_tip` (old
     tips solved for width) also holds old tips that became channel cells.
     Each failing cell counts once per parent, in the first system where it fails; a first
     failure that cannot be used (system not saved, < 3 comparison cells, cell outside the
     set) is listed in `skipped_first_failures` and not counted later.
     Selection: for pbar > 0 a cell fails exactly when S/K > pbar, so failing cells favour
     low K and high S by construction and pct_gap_ratio is near 1 by construction. Low S
     therefore runs against the selection. Whether thinness alone raises S/K is not
     assumed: the width-scaling slope measures it. New tips (imposed tips that were not
     tips before the step) are the thinnest imposed tips and have wide neighbours, so they
     rank high on the edge-geometry measures by construction; a sensitivity test leaves
     them out. Cells with pbar <= 0 (neighbours already negative) fail whatever K is;
     they are listed but left out of the tests.
     F is the last assembly of the supply check; w, p and L are the returned fields. For
     fixed-width cells (imposed tips, contact-bound cells) the two widths are the same.
"""
from __future__ import annotations

import collections
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

RESEARCH = Path(__file__).resolve().parents[1]
BATCH = RESEARCH / "batchA"
OUT = BATCH / "analysis"


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


KEYS = ("S", "S_over_w", "K", "K_over_halfwidth_bound", "min_edge_ratio", "w_m", "dsigma", "gap_ratio")
TESTED = ("S", "S_over_w", "K", "K_over_halfwidth_bound", "min_edge_ratio", "w_m", "dsigma")
WIDTH_CUBIC_RTOL = 1e-9  # allowed relative spread of F / ((w_i + w_j)/2)^3 per direction
# Kernel families that keep the vendor flux operator (the wet families install WetFlux).
VENDOR_FLUX_FAMILIES = frozenset({"v16", "v17", "v18"})
SPLIT_KEYS = ("dlog_S_over_K", "dlog_S_over_w", "dlog_w3_over_K", "minus2_dlog_w")


def midrank(value: float, sample: np.ndarray) -> float:
    """Mid-rank percentile of `value` in `sample`; NaN entries are dropped, NaN gives NaN."""
    sample = sample[~np.isnan(sample)]
    if value != value or not len(sample):
        return float("nan")
    return float((np.sum(sample < value) + 0.5 * np.sum(sample == value)) / len(sample))


# ----------------------------------------------------------------------------- 0.3
def replay_summary(manifest: list[dict]) -> tuple[list[dict], dict]:
    rows = []
    for item in manifest:
        if item["purpose"] != "0.3 replay":
            continue
        gate = read_json(BATCH / "gate" / f"{item['run_id']}.json") or {}
        cmp = read_json(BATCH / "compare" / f"{item['run_id']}.json") or {}
        rows.append({"run_id": item["run_id"], "parent": item["original_run"], "depth_m": item["depth_m"],
                     "family": item["family"], "original_first_status": item["original_first_status"],
                     "gate_status": gate.get("status"), "gate_passed": gate.get("passed"),
                     "replay_status": (gate.get("attempts") or [{}])[0].get("status"),
                     "identical": cmp.get("identical"), "identical_on_criterion": cmp.get("identical_on_criterion"),
                     "unverified": ";".join(Path(u).name for u in cmp.get("unverified", [])),
                     "compared_rows": cmp.get("compared_rows"), "reasons": " | ".join(cmp.get("reasons", [])[:3]),
                     "first_attempt_wall_s": (gate.get("timing") or {}).get("first_attempt_wall_s"),
                     "original_first_wall_s": item["original_first_wall_s"]})
    parents = {}
    for row in rows:
        parents.setdefault(row["parent"], []).append(row)
    per_parent = {p: {"replays": len(r), "all_identical_on_criterion": len(r) == 3 and all(x["identical_on_criterion"] for x in r),
                      "all_identical_strict": len(r) == 3 and all(x["identical"] for x in r),
                      "original_first_status": r[0]["original_first_status"], "family": r[0]["family"]}
                  for p, r in parents.items()}
    passed = sum(v["all_identical_on_criterion"] for v in per_parent.values())
    summary = {"parents": len(per_parent), "parents_all_three_identical_on_criterion": passed,
               "parents_all_three_identical_strict": sum(v["all_identical_strict"] for v in per_parent.values()),
               "criterion": ">= 18 of 20", "criterion_met": len(per_parent) == 20 and passed >= 18,
               "replays": len(rows), "replays_identical_on_criterion": sum(bool(r["identical_on_criterion"]) for r in rows),
               "unverified_logs": sorted({u for r in rows for u in r["unverified"].split(";") if u}),
               "per_parent": per_parent}
    return rows, summary


# ----------------------------------------------------------------------------- 1.3(a)
def step_summary(manifest: list[dict]) -> list[dict]:
    rows = []
    for item in manifest:
        if item["purpose"] != "1.3(a) step reduction":
            continue
        gate = read_json(BATCH / "gate" / f"{item['run_id']}.json") or {}
        cmp = read_json(BATCH / "compare" / f"{item['run_id']}.json") or {}
        attempt = (gate.get("attempts") or [{}])[0]
        rows.append({"run_id": item["run_id"], "parent": item["original_run"], "depth_m": item["depth_m"],
                     "family": item["family"], "factor": f"{item['first_dt_base']}^{item['first_dt_power']}",
                     "original_first_status": item["original_first_status"],
                     "replay_dt_s": attempt.get("forwarded_dt_s"), "replay_status": attempt.get("status"),
                     "replay_wall_s": attempt.get("wall_s"), "gate_passed": gate.get("passed"),
                     "original_retry_with_same_dt": cmp.get("original_counterpart"),
                     "original_status_at_same_dt": cmp.get("original_status"),
                     "identical_on_criterion_to_original_retry": cmp.get("identical_on_criterion"),
                     "identical_strict_to_original_retry": cmp.get("identical"),
                     "reasons": " | ".join(cmp.get("reasons", [])[:3])})
    return rows


# ----------------------------------------------------------------------------- 1.2
def mesh_stride(z) -> int | None:
    """y stride of the Cartesian mesh: the one |id difference| other than 1 among the
    off-diagonal entries of F between unknowns, or None if there is not exactly one."""
    ids = z["ids"].astype(int)
    n = len(ids)
    indices, indptr = z["F_indices"], z["F_indptr"]
    rows = np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))
    mask = (indices != rows) & (indices < n) & (rows < n)
    strides = set(np.unique(np.abs(ids[rows[mask]] - ids[indices[mask]])).tolist()) - {1}
    return strides.pop() if len(strides) == 1 else None


def direction(a: int, b: int, stride: int) -> str:
    """Face direction between two neighbouring cells of the Cartesian mesh (by global index)."""
    gap = abs(a - b)
    if gap == 1:
        return "x"
    if gap == stride:
        return "y"
    raise ValueError(f"cells {a} and {b} are not face neighbours (stride {stride})")


def flux_constants(z, stride: int) -> dict[str, float] | None:
    """Per-direction c with F_ij = c ((w_i + w_j)/2)^3 on every edge between two fixed-width
    cells (imposed tips, contact-bound cells), or None if F does not follow that law."""
    ids = z["ids"].astype(int)
    n = len(ids)
    data, indices, indptr, w = z["F_data"], z["F_indices"], z["F_indptr"], z["w"]
    fixed = np.isin(ids, np.concatenate([z["tips"], z["active"]]).astype(int))
    ratios: dict[str, list] = {"x": [], "y": []}
    for i in np.flatnonzero(fixed):
        cols, coef = indices[indptr[i]:indptr[i + 1]], data[indptr[i]:indptr[i + 1]]
        for j, f in zip(cols, coef):
            if j != i and j < n and fixed[j] and f > 0 and w[i] + w[j] > 0:
                ratios[direction(ids[i], ids[j], stride)].append(f / ((w[i] + w[j]) / 2) ** 3)
    out = {}
    for key, values in ratios.items():
        values = np.array(values)
        if not len(values) or values.max() / values.min() - 1 > WIDTH_CUBIC_RTOL:
            return None
        out[key] = float(np.median(values))
    return out


def decompose_system(z, constants: dict[str, float] | None, stride: int | None) -> dict:
    """Per-row S, K, pbar, dsigma and edge geometry for every continuity row of one saved
    supply system; `constants` from flux_constants (None: no edge geometry)."""
    ids = z["ids"].astype(int)
    n = len(ids)
    data, indices, indptr = z["F_data"], z["F_indices"], z["F_indptr"]
    dt, area = float(z["dt"]), float(z["area"])
    p, w, old_w, Q, L, sigma = z["p"], z["w"], z["old_w"], z["Q"], z["L"], z["sigma"]
    nan = float("nan")
    out = {}
    for r in range(n):
        cols, coef = indices[indptr[r]:indptr[r + 1]], data[indptr[r]:indptr[r + 1]]
        keep = (cols != r) & (cols < n)
        K = float(coef[keep].sum())
        if not K > 0:
            continue
        nb = cols[keep]
        S = (float(w[r] - old_w[r]) / dt - float(Q[r]) / area + float(L[r]) / (dt * area))
        pbar = float(np.dot(coef[keep], p[nb]) / K)
        dsigma = float(sigma[r] - np.dot(coef[keep], sigma[nb]) / K)
        spacing = float(np.spacing(abs(pbar))) if pbar else nan
        dw = float(w[r] - old_w[r])
        width = float(w[r])
        geometry = {"min_edge_ratio": nan, "faces_below_075": None, "K_over_halfwidth_bound": nan}
        if constants is not None and width > 0:
            faces = keep & (coef > 0)
            c = np.array([constants[direction(ids[r], ids[j], stride)] for j in cols[faces]])
            edges = (coef[faces] / c) ** (1 / 3)
            geometry = {"min_edge_ratio": float(edges.min() / width),
                        "faces_below_075": int(np.sum(edges < 0.75 * width)),
                        "K_over_halfwidth_bound": K / float(c.sum() * (width / 2) ** 3)}
        out[int(ids[r])] = {"S": S, "S_over_w": S / width if width > 0 else nan, "K": K, "pbar": pbar,
                            "p": float(p[r]), "w_m": width, "dw_m": dw, "dsigma": dsigma, **geometry,
                            # pbar <= 0: the neighbours are already negative, the ratio has no meaning
                            "gap_ratio": (S / K) / pbar if pbar > 0 else nan,
                            "ulp_flux_over_storage": (dt * area * K * spacing) / abs(area * dw) if dw else None}
    return out


def _log_terms(t: dict) -> np.ndarray:
    return np.log10([t["S"] / t["K"], t["S"] / t["w_m"], t["w_m"] ** 3 / t["K"], t["w_m"]])


def _usable(group: list[dict]) -> list[dict]:
    return [t for t in group if t["S"] > 0 and t["K"] > 0 and t["w_m"] > 0]


def width_slope(group: list[dict]) -> dict | None:
    """Least-squares slope of log10(S/K) on log10(w) over the group's cells with S, K, w > 0."""
    usable = _usable(group)
    if len(usable) < 3:
        return None
    x = np.log10([t["w_m"] for t in usable])
    y = np.log10([t["S"] / t["K"] for t in usable])
    if not np.ptp(x) > 0:
        return None
    slope = float(np.polyfit(x, y, 1)[0])
    return {"n": len(usable), "slope": slope, "r2": float(np.corrcoef(x, y)[0, 1] ** 2)}


def log_split(cell: dict, group: list[dict], reference: list[dict]) -> dict:
    """Excess of log10(S/K) split into dlog(S/w) + dlog(w^3/K) - 2 dlog(w), twice:
    - mean_*: against the mean of logs over `reference` (the role group without new
      tips); exact, the terms sum to dlog(S/K);
    - median_*: against the median of each term over `group`; the terms do not sum
      exactly, the remainder is median_residual.
    The two references differ by up to about 1 dex per term (log w^3/K is skewed), so
    only what holds under both is read from the split. NaN unless S, K, w > 0 and the
    reference has >= 3 usable cells."""
    nan = {f"{kind}_{key}": float("nan") for kind in ("mean", "median") for key in SPLIT_KEYS}
    usable, ref = _usable(group), _usable(reference)
    if len(usable) < 3 or len(ref) < 3 or cell not in usable:
        return {**nan, "median_residual": float("nan")}
    out = {}
    for kind, d in (("mean", _log_terms(cell) - np.mean([_log_terms(t) for t in ref], axis=0)),
                    ("median", _log_terms(cell) - np.median([_log_terms(t) for t in usable], axis=0))):
        parts = (float(d[0]), float(d[1]), float(d[2]), float(-2 * d[3]))
        out.update({f"{kind}_{key}": value for key, value in zip(SPLIT_KEYS, parts)})
        if kind == "median":
            out["median_residual"] = parts[0] - sum(parts[1:])
    return out


def empty_split() -> dict:
    return {**{f"{kind}_{key}": float("nan") for kind in ("mean", "median") for key in SPLIT_KEYS},
            "median_residual": float("nan")}


def parent_medians(rows: list[dict]) -> dict:
    def median(key: str):
        values = [r[key] for r in rows if r.get(key) is not None and r[key] == r[key]]
        return float(np.median(values)) if values else None
    return {f"median_{prefix}_{key}": median(f"{prefix}_{key}")
            for prefix in ("pct", "role_pct") for key in KEYS if not (prefix == "role_pct" and key == "gap_ratio")}


def sign_tests(by_parent: dict[str, list[dict]]) -> dict:
    """Two-sided sign test over parents of the per-parent median percentile against 0.5."""
    medians = {k: parent_medians(v) for k, v in by_parent.items() if v}
    out = {"parents": len(medians)}
    for prefix in ("pct", "role_pct"):
        for key in TESTED:
            values = [m[f"median_{prefix}_{key}"] for m in medians.values() if m[f"median_{prefix}_{key}"] is not None]
            above, below = sum(x > 0.5 for x in values), sum(x < 0.5 for x in values)
            out[f"parents_median_{prefix}_{key}"] = {
                "above_half": above, "below_half": below,
                "sign_test_p_two_sided": float(binomtest(below, below + above, 0.5).pvalue) if below + above else None}
    return out


def supply_summary(manifest: list[dict]) -> tuple[list[dict], dict]:
    cell_rows, skipped, per_parent, slopes = [], [], {}, []
    for item in manifest:
        if item["purpose"] != "1.2 supply capture":
            continue
        directory = BATCH / "capture" / item["run_id"]
        index = [json.loads(line) for line in (directory / "index.jsonl").read_text(encoding="utf-8").splitlines()
                 if line.strip()] if (directory / "index.jsonl").is_file() else []
        seen, systems, width_cubic = set(), 0, []
        for entry in index:
            row = entry.get("row") or {}
            failing = {int(c) for c in row.get("new_negative_ids", []) + row.get("infeasible_storage_ids", [])}
            failing -= seen
            if not failing:
                continue
            seen |= failing  # first failure only, whether or not this system can be used

            def skip(reason: str, cells: set) -> None:
                skipped.append({"run_id": item["run_id"], "sequence": entry.get("sequence"),
                                "cells": sorted(cells), "reason": reason})
            if not entry.get("saved"):
                skip("system not saved", failing)
                continue
            with np.load(directory / entry["file"], allow_pickle=False) as z:
                stride = mesh_stride(z)
                vendor = item["family"] in VENDOR_FLUX_FAMILIES and stride is not None
                constants = flux_constants(z, stride) if vendor else None
                terms = decompose_system(z, constants, stride)
                imposed = set(z["tips"].astype(int).tolist())  # imposed-width tips of the current front
                active = set(z["active"].astype(int).tolist())  # contact-bound (closed) cells, width fixed
                limited = set(z["limited_assembled"].astype(int).tolist())
                old_tips = set(z["old_EltTip"].astype(int).tolist())
                fill = dict(zip(z["old_EltTip"].astype(int).tolist(), z["old_FillF"].tolist()))
            tips = ((imposed | active | old_tips) - limited) & set(terms)
            if len(tips) < 3:
                skip("fewer than 3 comparison cells", failing)
                continue
            systems += 1
            width_cubic.append(constants is not None)

            def role(cell: int) -> str:
                return "imposed_tip" if cell in imposed else "contact_bound" if cell in active else "solved_tip"

            arrays = {key: np.array([terms[c][key] for c in tips]) for key in KEYS}
            # Same-role control: imposed tips get their storage from the asymptote, contact-bound
            # cells have fixed width (S is leakoff only), solved tips get width from elasticity.
            groups = {}
            for c in tips:
                groups.setdefault(role(c), set()).add(c)
            same_role = {c: {key: np.array([terms[x][key] for x in group]) for key in KEYS}
                         for group in groups.values() if len(group) >= 3 for c in group}
            for name, group in sorted(groups.items()):
                fit = width_slope([terms[c] for c in group])
                if fit:
                    slopes.append({"run_id": item["run_id"], "family": item["family"], "sequence": entry["sequence"],
                                   "role": name, "width_cubic_flux": constants is not None, **fit})
            for cell in sorted(failing & tips):
                t = terms[cell]
                role_pct = {f"role_pct_{key}": midrank(t[key], same_role[cell][key]) if cell in same_role else None
                            for key in KEYS if key != "gap_ratio"}
                members = groups[role(cell)]
                reference = [terms[c] for c in members if not (c in imposed and c not in old_tips)]
                split = (log_split(t, [terms[c] for c in members], reference) if constants is not None
                         else empty_split())
                cell_rows.append({"run_id": item["run_id"], "depth_m": item["depth_m"], "family": item["family"],
                                  "sequence": entry["sequence"], "call": row.get("call"), "iteration": row.get("iteration"),
                                  "cell": cell, "kind": "infeasible" if cell in row.get("infeasible_storage_ids", []) else "new_negative",
                                  "role": role(cell), "role_group_size": len(groups[role(cell)]),
                                  "old_tip": cell in old_tips, "new_tip": cell in imposed and cell not in old_tips,
                                  "test_cell": t["pbar"] > 0, "width_cubic_flux": constants is not None,
                                  "old_FillF": fill.get(cell), "tips_in_system": len(tips),
                                  **t, **{f"pct_{key}": midrank(t[key], arrays[key]) for key in KEYS}, **role_pct,
                                  **split})
            outside = failing - tips
            if outside:
                skip("outside comparison set (channel cell, pressure-limited or K <= 0)", outside)
        mine = [r for r in cell_rows if r["run_id"] == item["run_id"]]
        tested = [r for r in mine if r["test_cell"]]
        per_parent[item["run_id"]] = {
            "systems_used": systems, "systems_width_cubic_flux": sum(width_cubic),
            "failing_tip_cells": len(mine), "test_cells": len(tested),
            "excluded_pbar_nonpositive": [r["cell"] for r in mine if not r["test_cell"]],
            "new_tips": [r["cell"] for r in mine if r["new_tip"]],
            "roles_test_cells": dict(collections.Counter(r["role"] for r in tested)), **parent_medians(tested)}
    tested = [r for r in cell_rows if r["test_cell"]]
    by_parent = collections.defaultdict(list)
    old_only = collections.defaultdict(list)
    for r in tested:
        by_parent[r["run_id"]].append(r)
        if not r["new_tip"]:
            old_only[r["run_id"]].append(r)
    summary = {"failing_tip_cells": len(cell_rows), "test_cells": len(tested),
               "excluded_pbar_nonpositive": [f"{r['run_id']}:{r['cell']}" for r in cell_rows if not r["test_cell"]],
               "new_tips": [f"{r['run_id']}:{r['cell']}" for r in cell_rows if r["new_tip"]],
               "roles_all": dict(collections.Counter(r["role"] for r in cell_rows)),
               "roles_test_cells": dict(collections.Counter(r["role"] for r in tested)),
               "parents_without_width_cubic_flux": sorted(k for k, v in per_parent.items()
                                                          if v["systems_used"] and v["systems_width_cubic_flux"] == 0),
               "skipped_first_failures": skipped, "per_parent": per_parent,
               "width_scaling": slopes,
               "tests": sign_tests(by_parent), "sensitivity_without_new_tips": sign_tests(old_only)}
    return cell_rows, summary


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((BATCH / "manifest.json").read_text(encoding="utf-8"))
    replay_rows, replay = replay_summary(manifest)
    step_rows = step_summary(manifest)
    cell_rows, supply = supply_summary(manifest)
    write_csv(OUT / "replay_0_3.csv", replay_rows)
    write_csv(OUT / "step_1_3a.csv", step_rows)
    write_csv(OUT / "supply_1_2_cells.csv", cell_rows)
    ledger = read_json(BATCH / "runner_ledger.json") or {}
    summary = {"replay_0_3": replay, "step_1_3a": step_rows, "supply_1_2": supply,
               "wall_clock_used_h": round(ledger.get("used_wall_s", 0.0) / 3600, 3)}
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"0.3": {k: replay[k] for k in ("parents", "parents_all_three_identical_on_criterion",
                                                      "parents_all_three_identical_strict", "criterion_met")},
                      "1.3a_runs": len(step_rows), "1.2_failing_tip_cells": supply["failing_tip_cells"],
                      "1.2_test_cells": supply["test_cells"],
                      "wall_clock_used_h": summary["wall_clock_used_h"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
