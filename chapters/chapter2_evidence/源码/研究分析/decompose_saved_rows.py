"""Three-term decomposition of saved EHL continuity rows (research plan 1.2, read-only part).

For a channel or stagnant-tip row i of the saved flow matrix F (row sum ~ 0),
    dt*A*sum_j F_ij p_j + dt*Q_i - A*dw_i - L_i = r_i
can be rewritten with K_i = sum_{j!=i} F_ij and pbar_i = sum_{j!=i} F_ij p_j / K_i as
    p_i = pbar_i - S_i / K_i,   S_i = dw_i/dt - Q_i/A + L_i/(dt*A)   [m/s],
if the stored row sum is exactly 0. The three terms are the neighbour-weighted pressure
pbar_i, the net storage rate S_i (dominated by dw/dt), and the inverse mobility 1/K_i.

Resolution diagnostics (float64):
- rho_i = |S_i| / (K_i * spacing(p_i)): the needed pressure gap in ulps of p_i. rho < 1
  means the gap is below one ulp of the absolute pressure.
- ulp flux u_i = dt*A*K_i*spacing(p_i): the volume one ulp of p_i moves through the row.
  The residual in units of u_i says how far the returned p_i is from the best
  representable value; `best_residual_*` moves only p_i by up to 4 ulps.
- rowsum flux dt*A*p_i*sum_j F_ij: spurious volume from a stored row sum that is not
  exactly 0 (rounded diagonal) acting on the absolute pressure.
Neither diagnostic alone proves that rounding caused a rejection; both scale with K_i*|p_i|.

Inputs (not modified): an a168-style capture folder and the source checkpoint of the
same run. Only numpy/scipy are imported; no solver code, assembly or linear solve.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse

RESEARCH = Path(__file__).resolve().parents[1]
CAMPAIGN = RESEARCH.parent / "16_煤层PL3D_150m_3m_180s_20261027"
CAPTURE = CAMPAIGN / "a168/run_cumulative_bounded/iteration_capture/matrices/first_rejected"
SOURCE = CAMPAIGN / "a168/sources/z2058_last_qualified_1301"
FOCUS = (14750, 14589, 14749)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint_arrays(source: Path, names: tuple[str, ...]) -> tuple[dict, float]:
    """Arrays and cell area from the frozen checkpoint, checked against the schema digests."""
    schema = json.loads((source / "capture/checkpoint_schema.json").read_text(encoding="utf-8"))
    attributes = schema["attributes"]
    out = {}
    with np.load(source / "capture/checkpoint.npz", allow_pickle=False) as z:
        for name in names:
            node = attributes[name]
            array = z[node["key"]].copy()
            if hashlib.sha256(array.tobytes()).hexdigest() != node["sha256_bytes"]:
                raise ValueError(f"Checkpoint array {name} does not match its schema digest")
            out[name] = array
    node = attributes["mesh"]["attributes"]["EltArea"]
    area = float.fromhex(node["hex"]) if node["kind"] == "float" else float(node["value"])
    return out, area


def stats(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=float)
    if not values.size:
        return {"count": 0}
    return {"count": int(values.size), "min": float(values.min()), "median": float(np.median(values)),
            "max": float(values.max())}


def decompose(capture: Path, source: Path) -> dict:
    meta = json.loads((capture / "capture.json").read_text(encoding="utf-8"))
    for name, digest in meta["files_sha256"].items():
        if sha(capture / name) != digest:
            raise ValueError(f"{name} does not match capture.json")
    F = sparse.load_npz(capture / "F.npz").tocsr()
    with np.load(capture / "vectors.npz", allow_pickle=False) as z:
        v = {k: z[k].copy() for k in z.files}
    with np.load(capture / "actual_final_fields.npz", allow_pickle=False) as z:
        final = {k: z[k].copy() for k in z.files}
    # actual_final_fields.npz is not in capture.json; bind w and p to candidate_binding.json.
    binding = json.loads((capture / "candidate_binding.json").read_text(encoding="utf-8"))
    bound = list(binding["exact_current_tuple_key"])[1:]
    if bound != [hashlib.sha256(final[k].tobytes()).hexdigest() for k in ("w", "p")]:
        raise ValueError("actual_final_fields.npz does not match candidate_binding.json")
    old, area = checkpoint_arrays(source, ("EltTip", "FillF", "l", "v"))
    ids = v["ids"].astype(int)
    n, dt = len(ids), float(v["dt"])
    if F[:, n:].nnz:
        raise ValueError("Unexpected non-zero boundary column in F")
    w, p, L = final["w"], final["p"], final["L"]
    fill = dict(zip(old["EltTip"].astype(int).tolist(), old["FillF"].tolist()))
    groups = {"imposed_tip": set(v["tips"].astype(int).tolist()),
              "contact_bound": set(v["active"].astype(int).tolist()),
              "pressure_limited": set(v["limited"].astype(int).tolist())}
    # "Stagnant tip = free cell that was an old tip" holds only if the footprint is unchanged.
    old_crack, _ = checkpoint_arrays(source, ("EltCrack",))
    if set(ids.tolist()) != set(old_crack["EltCrack"].astype(int).tolist()):
        raise ValueError("Footprint changed; the stagnant-tip classification would be wrong")
    stagnant = {c for c in v["free"].astype(int).tolist() if c in fill}
    rows = []
    for r, cell in enumerate(ids.tolist()):
        if cell in groups["pressure_limited"]:
            continue  # pressure equality rows, not continuity rows
        start, stop = F.indptr[r], F.indptr[r + 1]
        cols, coef = F.indices[start:stop], F.data[start:stop]
        off = cols != r
        K = float(coef[off].sum())
        neighbours = ids[cols[off]]
        pbar = float(np.dot(coef[off], p[neighbours]) / K) if K > 0 else float("nan")
        dw = float(w[cell] - v["old_width"][cell])
        S = dw / dt - float(v["Q"][cell]) / area + float(L[cell]) / (dt * area)
        flow_float = dt * area * float(np.dot(coef, p[ids[cols]]))
        flow_difference = dt * area * float(np.dot(coef[off], p[neighbours] - p[cell]))  # exact differences (Sterbenz)
        residual = flow_float + dt * float(v["Q"][cell]) - area * dw - float(L[cell])
        spacing = float(np.spacing(abs(p[cell]))) if p[cell] else float("nan")
        row_sum = float(coef.sum())
        # Flux of one ulp of p_i through this row, and the spurious flux of a non-zero
        # stored row sum acting on the absolute pressure.
        ulp_flux = dt * area * K * spacing if K > 0 and spacing == spacing else float("nan")
        rowsum_flux = dt * area * float(p[cell]) * row_sum
        diag = coef[~off]
        shifted = []
        for k in range(-4, 5):  # move only p_i by k ulps, others fixed
            trial = p.copy()
            trial[cell] = float(p[cell]) + k * spacing
            shifted.append(dt * area * float(np.dot(coef, trial[ids[cols]])) + dt * float(v["Q"][cell])
                           - area * dw - float(L[cell]))
        best = min(shifted, key=abs)
        group = ("focus" if cell in FOCUS else
                 "imposed_tip" if cell in groups["imposed_tip"] else
                 "contact_bound" if cell in groups["contact_bound"] else
                 "stagnant_tip" if cell in stagnant else "channel")
        rows.append({"cell": cell, "row": r, "group": group, "K_m_per_Pa_s": K, "pbar_Pa": pbar,
                     "p_Pa": float(p[cell]), "S_m_per_s": S, "dw_over_dt_m_per_s": dw / dt,
                     "needed_gap_Pa": S / K if K > 0 else float("nan"),
                     "spacing_of_p_Pa": spacing,
                     "rho": (abs(S) / (K * spacing) if S else 0.0) if K > 0 and spacing == spacing else float("nan"),
                     "storage_m3": area * dw, "flow_float_m3": flow_float,
                     "flow_difference_m3": flow_difference, "residual_m3": residual,
                     "ulp_flux_m3": ulp_flux, "residual_in_ulp_flux": residual / ulp_flux if ulp_flux else float("nan"),
                     "row_sum": row_sum, "diagonal": float(diag[0]) if len(diag) else None,
                     "rowsum_flux_m3": rowsum_flux, "best_residual_m3_p_shift_4ulp": best,
                     "best_residual_in_ulp_flux": best / ulp_flux if ulp_flux else float("nan"),
                     "old_FillF": fill.get(cell), "old_wet_aperture_m": (float(v["old_width"][cell]) / fill[cell]
                                                                     if fill.get(cell) else None),
                     "sigma_MPa": float(v["sigma"][cell]) / 1e6})
    summary = {}
    for name in ("focus", "stagnant_tip", "imposed_tip", "contact_bound", "channel"):
        subset = [row for row in rows if row["group"] == name]
        rho = np.array([row["rho"] for row in subset if row["rho"] == row["rho"]])
        summary[name] = {"rows": len(subset), "rho": stats(rho), "rows_rho_below_1": int(np.sum(rho < 1)),
                         "K": stats([row["K_m_per_Pa_s"] for row in subset]),
                         "abs_residual_m3": stats([abs(row["residual_m3"]) for row in subset]),
                         "sum_residual_m3": float(sum(row["residual_m3"] for row in subset)),
                         "old_FillF": stats([row["old_FillF"] for row in subset if row["old_FillF"] is not None])}
    top = sorted(rows, key=lambda row: abs(row["residual_m3"]), reverse=True)[:12]
    return {"inputs": {"capture": str(capture), "source": str(source), "files_sha256_verified": True,
                       "old_time_s": float(v["old_time"]), "dt_s": dt, "area_m2": area,
                       "F_is_from": meta["F_origin"], "fields_are": "actual returned w, p, L of the rejected candidate"},
            "no_assembly": True, "no_linear_solve": True, "no_PDE": True,
            "caveat": ("F is the last assembled flow matrix at the final iterate x_k, while w, p, L are the "
                       "returned candidate fields; FillF is the old (accepted) state's value."),
            "groups": summary, "focus_rows": [row for row in rows if row["group"] == "focus"],
            "largest_residual_rows": top}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--capture", type=Path, default=CAPTURE)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=RESEARCH / "batchA/eq12/z2058_14750_decomposition.json")
    args = parser.parse_args()
    result = decompose(args.capture, args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"groups": result["groups"]}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
