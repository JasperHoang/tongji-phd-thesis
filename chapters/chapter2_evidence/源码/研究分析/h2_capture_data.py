"""Load saved supply systems and reproduce batch A's original cell rankings.

All parsing is read-only. The existing decompose_system and flux_constants are
the sole definitions of the continuity and mobility terms. Full parent geometry
is preferred; the prescribed captured-neighbor rule is separately identified.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_batch_a as analysis
import interface_tests_v2 as interface
import numpy as np
import pandas as pd
from handoff_data import (
    CAMPAIGN,
    R,
    first_failures,
    read_json,
    read_records,
    state_time,
    write_csv,
    write_json,
)
from interface_side_test import row_boundaries
from resolve_run_compat import resolve_run

PURPOSES = {"1.2 supply capture", "H2-2 supply capture", "H2-3 wet capture"}


def read_items(path: Path) -> list[dict]:
    """Select only the three declared capture purposes, refusing an empty input."""
    items = [item for item in read_json(path) if item["purpose"] in PURPOSES]
    if not items:
        raise ValueError(f"No declared supply captures in {path}")
    return items


def saved_systems(item: dict, capture_dir: Path):
    """Yield first-failure entries, marking missing systems rather than reusing later failures."""
    directory = capture_dir / item["run_id"]
    index = [row for _, row in read_records(directory / "index.jsonl")]
    for entry, first in first_failures(index):
        if not entry.get("saved"):
            yield entry, first, None, {}, None, None
            continue
        with np.load(directory / entry["file"], allow_pickle=False) as loaded:
            z = {key: np.array(loaded[key], copy=True) for key in loaded.files}
        stride = analysis.mesh_stride(z)
        vendor = item["family"] in analysis.VENDOR_FLUX_FAMILIES and stride is not None
        constants = analysis.flux_constants(z, stride) if vendor else None
        terms = analysis.decompose_system(z, constants, stride)
        yield entry, first, z, terms, constants, stride


def role_groups(z: dict, terms: dict) -> tuple:
    """Reproduce the original comparison set and role precedence exactly."""
    imposed = set(z["tips"].astype(int).tolist())
    active = set(z["active"].astype(int).tolist())
    old_tips = set(z["old_EltTip"].astype(int).tolist())
    limited = set(z["limited_assembled"].astype(int).tolist())
    pool = ((imposed | active | old_tips) - limited) & set(terms)
    roles = {cell: "imposed_tip" if cell in imposed else
             "contact_bound" if cell in active else "solved_tip" for cell in pool}
    groups = {role: {cell for cell in pool if roles[cell] == role} for role in set(roles.values())}
    return pool, roles, groups, imposed, active, old_tips


def legacy_rank_rows(items: list[dict], capture_dir: Path) -> list[dict]:
    """Independent input loader reproducing the existing same-role percentiles."""
    result = []
    for item in items:
        for entry, first, z, terms, constants, _ in saved_systems(item, capture_dir):
            if z is None:
                continue
            pool, roles, groups, imposed, _, old_tips = role_groups(z, terms)
            if len(pool) < 3:
                continue
            arrays = {key: np.array([terms[c][key] for c in pool]) for key in analysis.KEYS}
            for cell in sorted(first & pool):
                group = groups[roles[cell]]
                t = terms[cell]
                same = {f"role_pct_{key}": analysis.midrank(t[key], np.array([terms[c][key] for c in group]))
                        if len(group) >= 3 else None for key in analysis.KEYS if key != "gap_ratio"}
                result.append({"run_id": item["run_id"], "depth_m": item["depth_m"],
                               "family": item["family"], "sequence": entry["sequence"], "cell": cell,
                               "role": roles[cell], "old_tip": cell in old_tips,
                               "new_tip": cell in imposed and cell not in old_tips,
                               "test_cell": t["pbar"] > 0, "width_cubic_flux": constants is not None,
                               **{f"pct_{key}": analysis.midrank(t[key], arrays[key]) for key in analysis.KEYS},
                               **same})
    return result


def regression(output: Path) -> None:
    """Check original function and the new loader against the frozen batch A table."""
    manifest = read_json(R / "batchA/manifest.json")
    cells, _ = analysis.supply_summary(manifest)
    write_csv(output / "regression_cells.csv", cells, "batchA_capture")
    expected = pd.read_csv(R / "batchA/analysis/supply_1_2_cells.csv", encoding="utf-8-sig")
    generated = pd.DataFrame(cells)
    loaded = pd.DataFrame(legacy_rank_rows(read_items(R / "batchA/manifest.json"),
                                          R / "batchA/capture"))
    write_csv(output / "loader_regression_cells.csv", loaded.to_dict("records"), "batchA_capture")
    identity = ["run_id", "depth_m", "cell", "role", "sequence", "test_cell", "old_tip", "new_tip"]
    numerical = [c for c in expected if c.startswith(("pct_", "role_pct_"))]
    comparisons = {}
    for name, frame in (("original_function", generated), ("new_loader", loaded)):
        if len(frame) != len(expected):
            raise RuntimeError(f"{name} regression row count differs")
        for column in identity:
            pd.testing.assert_series_equal(frame[column].reset_index(drop=True),
                                           expected[column].reset_index(drop=True),
                                           check_dtype=False, check_names=False)
        maximum = 0.
        for column in numerical:
            left = pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=float)
            right = pd.to_numeric(expected[column], errors="raise").to_numpy(dtype=float)
            if not np.allclose(left, right, rtol=0., atol=1e-12, equal_nan=True):
                raise RuntimeError(f"{name} differs in {column}")
            finite = np.isfinite(left) & np.isfinite(right)
            maximum = max(maximum, float(np.max(np.abs(left[finite] - right[finite]))) if finite.any() else 0.)
        comparisons[name] = {"passed": True, "rows": len(frame), "max_absolute_difference": maximum}
    write_json(output / "regression_report.json", {"passed": True, "comparisons": comparisons,
                                                  "identity_columns": identity, "numeric_columns": numerical,
                                                  "note": "Actual source columns are depth_m/cell, not case/cell_id."})


def capture_only_direction(z: dict, tips: np.ndarray, stride: int, n_cells: int) -> tuple:
    """Use exactly one captured, negative upper/lower old neighbor as the interior."""
    ids = z["ids"].astype(int)
    sd = dict(zip(ids, z["old_sgndDist"], strict=True))
    up, down = tips + stride, tips - stride
    upper_inside = np.array([int(cell) in sd and sd[int(cell)] < 0 for cell in up])
    lower_inside = np.array([int(cell) in sd and sd[int(cell)] < 0 for cell in down])
    valid = (up < n_cells) & (down >= 0) & (upper_inside != lower_inside)
    direction = np.where(upper_inside, 1, -1)
    return direction, valid


def parent_candidates(item: dict, capture_dir: Path, z: dict) -> tuple[list[Path], dict]:
    """Find exact-time full states from the starting checkpoint and run indices."""
    gate = read_json(capture_dir.parent / "gate" / f"{item['run_id']}.json")
    args = gate["entry_args"]
    start = Path(args[args.index("--source") + 1]) / args[args.index("--checkpoint") + 1]
    info = resolve_run(CAMPAIGN / item["original_run"] / "patch_evidence/pressure_supply/iterations.jsonl", CAMPAIGN)
    time = float(z["old_time"])
    candidates = []
    if start.is_file() and abs(state_time(start) - time) < 1e-9:
        candidates.append(start)
    for known, value in info["parents"].items():
        if known == time:
            candidates.append(Path(value))
    replay_output = Path(gate["output"])
    index = replay_output / "capture/accepted_full_index.jsonl"
    if index.is_file():
        for _, row in read_records(index):
            if row.get("time_s") == time:
                value = (row.get("full_state") or {}).get("path")
                if value:
                    candidates.append(Path(value if value.endswith(".npz") else value + ".npz"))
    unique = list(dict.fromkeys(candidates))
    return [p for p in unique if p.is_file()], info


def geometry(item: dict, capture_dir: Path, z: dict, segs: list) -> tuple[dict, dict]:
    """Apply the unchanged full-parent side classifier or the declared fallback."""
    candidates, info = parent_candidates(item, capture_dir, z)
    mesh = info["mesh"]
    if mesh is None:
        raise RuntimeError(f"Cannot resolve mesh for {item['run_id']}")
    tips = z["old_EltTip"].astype(int)
    nx, ny = mesh["nx"], mesh["ny"]
    ref = float(mesh["depth_reference_m"])
    parent = None
    for path in candidates:
        value = interface.load_full(path)
        if value is None:
            continue
        if not np.array_equal(value["tips"], tips) or abs(state_time(path) - float(z["old_time"])) >= 1e-9:
            raise RuntimeError(f"Captured parent identity differs: {path}")
        parent = value
        break
    n_cells = nx * ny
    fallback_direction, fallback_ok = capture_only_direction(z, tips, nx, n_cells)
    agreement = {"run_id": item["run_id"], "old_time_s": float(z["old_time"]),
                 "method": "full_parent" if parent is not None else "captured_neighbor",
                 "parent_npz": str(candidates[0]) if parent is not None else None}
    if parent is not None:
        cc, tips = parent["cc"], parent["tips"]
        n = len(cc)
        nx = len(np.unique(np.round(cc[:, 0], 9)))
        up, dn = tips + nx, tips - nx
        valid = (up < n) & (dn >= 0)
        sd_up = np.where(valid, parent["sd"][np.clip(up, 0, n - 1)], np.nan)
        sd_dn = np.where(valid, parent["sd"][np.clip(dn, 0, n - 1)], np.nan)
        finite = np.isfinite(sd_up) & np.isfinite(sd_dn)
        direction = np.where(sd_up > sd_dn, -1, 1)
        ambiguous = ~finite | (np.sign(sd_up) == np.sign(sd_dn))
        vert = (parent["alpha"] >= interface.DEG60) & valid
        ok = vert & ~ambiguous
        compared = ok & fallback_ok
        agreement.update(compared=int(compared.sum()),
                         same_direction=int(np.sum(direction[compared] == fallback_direction[compared])),
                         full_eligible=int(ok.sum()), fallback_eligible=int(fallback_ok.sum()))
        depth = ref - cc[tips, 1]
        y = cc[:, 1]
    else:
        if capture_dir == R / "batchA/capture":
            raise RuntimeError("A batch A first-attempt capture must have its exact full parent")
        direction, ok = fallback_direction, fallback_ok
        y = mesh["y0"] + np.arange(ny) * mesh["hy"]
        depth = ref - (mesh["y0"] + (tips // nx) * mesh["hy"])
    side = interface.classify_side(depth, direction, *row_boundaries(segs, ref, y))
    ok &= side != "tie"
    tops = np.array([s[0] for s in segs])
    rows = {}
    locations = {int(cell): i for i, cell in enumerate(z["ids"])}
    ribbon = set(z["old_EltRibbon"].astype(int))
    for i, cell in enumerate(tips):
        layer = int(np.searchsorted(tops, depth[i], side="right") - 1)
        neighbor = int(cell + direction[i] * nx)
        has_ribbon = bool(ok[i] and neighbor in ribbon and neighbor in locations)
        neighbor_depth = ref - (mesh["y0"] + (neighbor // nx) * mesh["hy"])
        neighbor_layer = int(np.searchsorted(tops, neighbor_depth, side="right") - 1)
        delta = (float(z["sigma"][locations[int(cell)]] - z["sigma"][locations[neighbor]])
                 if has_ribbon and int(cell) in locations else float("nan"))
        rows[int(cell)] = {"side": str(side[i]) if ok[i] else "ambiguous_or_nonvertical",
                          "direction": int(direction[i]), "layer": layer + 1, "depth_m": float(depth[i]),
                          "old_FillF": float(z["old_FillF"][i]), "old_l": float(z["old_l"][i]),
                          "old_v": float(z["old_v"][i]),
                          "abs_old_sgndDist": abs(float(z["old_sgndDist"][locations[int(cell)]]))
                          if int(cell) in locations else float("nan"),
                          "layer_between": float(layer != neighbor_layer) if has_ribbon else float("nan"),
                          "delta_sigma_tr": delta, "geometry_method": agreement["method"]}
    return rows, agreement

