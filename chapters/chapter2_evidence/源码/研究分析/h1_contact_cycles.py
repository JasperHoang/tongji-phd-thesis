"""H1-1 contact-cycle inventory, fixed distance controls and case-level inference.

Only campaign evidence is read. Exact parent matches and known mesh configurations
are required; unresolved records and conflicting parent copies remain explicit.
"""
from __future__ import annotations

import collections
import csv
import json
import logging
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from build_event_table import config_near, match_parent, mesh_from_config
from failure_cell_interface_test_v2 import (
    merged_segments,
    nearest_dist,
    percentile,
    table_interfaces,
)
from handoff_data import (
    ABANDONED,
    CAMPAIGN,
    LAYERS,
    R,
    configure_logging,
    holm,
    read_json,
    read_records,
    reserve,
    state_arrays,
    write_csv,
    write_json,
    write_table_manifest,
)
from interface_side_test import row_boundaries
from interface_tests_v2 import (
    DEG60,
    CaseAccumulator,
    classify_side,
    load_full,
    load_tips,
    side_test,
)
from resolve_run_compat import resolve_run
from scipy.stats import binomtest, wilcoxon

OUT = R / "handoff_H1H2/h1_1"


def locate(path: Path, survey: list[dict]) -> dict:
    """Resolve mesh by the prescribed priority, never from a depth in a directory name."""
    info = resolve_run(path, CAMPAIGN)
    info["mesh_source"] = "resolve_run:" + str(info.get("config_via"))
    if info["mesh"]:
        return info
    candidates = []
    nearby = config_near(path.parent, CAMPAIGN)
    if nearby:
        candidates.append((nearby, "config_near"))
    for parent in list(path.parents)[:6]:
        if parent == CAMPAIGN.parent:
            break
        manifest = parent / "launch_manifest.json"
        if manifest.is_file():
            source = read_json(manifest).get("config_source", {})
            if isinstance(source, dict) and source.get("path"):
                candidates.append((Path(source["path"]), "launch_manifest.config_source"))
        if (parent / "original_config.json").is_file():
            candidates.append((parent / "original_config.json", "original_config"))
    for row in survey:
        run = CAMPAIGN / row["run_dir"]
        if path.is_relative_to(run):
            args = json.loads(row["args_json"] or "[]")
            if "--source" in args:
                cfg = config_near(Path(args[args.index("--source") + 1]), CAMPAIGN)
                if cfg:
                    candidates.append((cfg, "survey.source"))
            if "--checkpoint" in args:
                checkpoint = Path(args[args.index("--checkpoint") + 1])
                if not checkpoint.is_absolute() and "--source" in args:
                    checkpoint = Path(args[args.index("--source") + 1]) / checkpoint
                cfg = config_near(checkpoint.parent, CAMPAIGN)
                if cfg:
                    candidates.append((cfg, "survey.checkpoint"))
    for config, source in candidates:
        if config.is_file():
            mesh = mesh_from_config(read_json(config))
            if mesh:
                info.update(mesh=mesh, config_path=config, mesh_source=source)
                return info
    info["mesh_source"] = "unresolved"
    return info


def inventory() -> tuple[list[dict], list[dict], dict]:
    """Find all cycle logs and construct exact-parent per-cell records."""
    result = subprocess.run(["rg", "--files", "--hidden", "--no-ignore", str(CAMPAIGN), "-g", "cycles.jsonl"],
                            capture_output=True, text=True, encoding="utf-8", check=True)
    paths = sorted(Path(line) for line in result.stdout.splitlines()
                   if Path(line).parent.name in {"contact_cycle", "predictor_contact"} or "warm_contact_qa" in line)
    with (R / "batchA/survey/runs.csv").open(encoding="utf-8-sig", newline="") as stream:
        survey = list(csv.DictReader(stream))
    files, cells, unresolved = [], [], []
    counts = collections.Counter(files=len(paths))
    for fid, path in enumerate(paths):
        info = locate(path, survey)
        mesh = info["mesh"]
        stats = collections.Counter()
        rows = list(read_records(path, stats))
        distributions = {field: dict(collections.Counter(str(row.get(field)) for _, row in rows))
                         for field in ("exact_repeat", "action", "accepted_fields_modified")}
        times = np.array(sorted(info["parents"]), dtype=float)
        parent_paths = [info["parents"][t] for t in times]
        matched = 0
        for line_no, row in rows:
            if mesh is None:
                continue
            parent, match = match_parent(float(row["old_time_s"]), times, parent_paths)
            matched += match == "exact"
            for cell in row.get("contact_ids", []):
                cell = int(cell)
                valid = 0 <= cell < mesh["nx"] * mesh["ny"]
                depth = mesh["depth_reference_m"] - (mesh["y0"] + (cell // mesh["nx"]) * mesh["hy"]) if valid else None
                cells.append({"file_id": fid, "line_no": line_no, "case_depth_m": mesh["case_depth_m"],
                              "depth_reference_m": mesh["depth_reference_m"], "old_time_s": row["old_time_s"],
                              "cell_id": cell, "depth_m": depth, "cell_in_mesh": valid,
                              "parent_npz": parent, "parent_match": match, "source_type": "campaign_log"})
                counts["invalid_ids"] += not valid
        record = {"file_id": fid, "path": str(path), "run_dir": str(info.get("run_dir")),
                  "mesh_source": info["mesh_source"], "config": str(info.get("config_path")),
                  "case_depth_m": mesh["case_depth_m"] if mesh else None,
                  "rows": len(rows), "exact_parent_rows": matched, "discarded_parent_rows": len(rows) - matched,
                  "bad_lines": stats["bad_lines"], "distributions": json.dumps(distributions, ensure_ascii=False),
                  **(mesh or {})}
        files.append(record)
        counts.update(stats)
        counts["parsed_rows"] += len(rows)
        if mesh is None:
            unresolved.append(record)
            counts["unresolved_rows"] += len(rows)
    write_csv(OUT / "cycles_inventory.csv", files, "campaign_log")
    write_csv(OUT / "unresolved.csv", unresolved, "campaign_log")
    frame = pd.DataFrame(cells)
    frame.to_parquet(OUT / "contact_events.parquet", index=False)
    write_json(OUT / "inventory_counts.json", dict(counts))
    return files, cells, dict(counts)


def control_pool(crack: np.ndarray, sd: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Match crack cells to the event's fixed absolute-distance interval."""
    values = np.abs(sd[cells])
    if not len(values) or not np.all(np.isfinite(values)):
        return np.array([], dtype=int)
    return crack[np.isfinite(sd[crack]) & (np.abs(sd[crack]) >= values.min()) &
                 (np.abs(sd[crack]) <= values.max())]


def parent_groups(cells: list[dict], segs: list) -> tuple[list[dict], list[dict], dict]:
    """Merge case-time events, checking copies before geometric analysis."""
    frame = pd.DataFrame(cells)
    frame = frame[(frame.parent_match == "exact") & frame.cell_in_mesh]
    iface = table_interfaces(segs)
    groups, descriptions = [], []
    stats = collections.Counter()
    for (case, time_s), rows in frame.groupby(["case_depth_m", "old_time_s"], sort=True):
        npzs = sorted(set(rows.parent_npz))
        parent = load_full(Path(npzs[0]))
        if parent is None or rows.depth_reference_m.nunique() != 1:
            stats["misaligned_or_ambiguous_parent"] += 1
            continue
        if any(set(load_tips(Path(path))) != set(parent["tips"]) for path in npzs[1:]):
            stats["copy_tip_set_mismatch"] += 1
            continue
        arrays, _ = state_arrays(Path(npzs[0]), ("EltCrack", "EltRibbon"))
        crack, ribbon = arrays["EltCrack"].astype(int), arrays["EltRibbon"].astype(int)
        cc, tips, sd = parent["cc"], parent["tips"], parent["sd"]
        ids = np.unique(rows.cell_id.to_numpy(int))
        valid = (ids >= 0) & (ids < len(cc))
        stats["invalid_parent_ids"] += int((~valid).sum())
        ids = ids[valid]
        if not len(ids):
            continue
        ref = float(rows.depth_reference_m.iloc[0])
        depth = ref - cc[:, 1]
        pool = control_pool(crack, sd, ids)
        event_tips = np.intersect1d(ids, tips)
        n = len(cc)
        nx = len(np.unique(np.round(cc[:, 0], 9)))
        up, down = tips + nx, tips - nx
        valid = (up < n) & (down >= 0)
        s_up, s_down = sd[np.clip(up, 0, n - 1)], sd[np.clip(down, 0, n - 1)]
        direction = np.where(s_up > s_down, -1, 1)
        ambiguous = ~np.isfinite(s_up) | ~np.isfinite(s_down) | (np.sign(s_up) == np.sign(s_down))
        vert = (parent["alpha"] >= DEG60) & valid
        side = classify_side(depth[tips], direction, *row_boundaries(segs, ref, cc[:, 1]))
        pos = {int(cell): i for i, cell in enumerate(tips)}
        groups.append({"case": int(case), "time": float(time_s), "primary_control": nearest_dist(depth[pool], iface)[0],
                       "primary_event": nearest_dist(depth[ids], iface)[0],
                       "tip_control": nearest_dist(depth[tips], iface)[0],
                       "tip_event": nearest_dist(depth[event_tips], iface)[0],
                       "fidx_any": np.array([pos[int(cell)] for cell in event_tips], dtype=int),
                       "side_ok": vert & ~ambiguous & (side != "tie"), "alpha_vert": vert,
                       "side": side, "direction": direction})
        descriptions.append({"case": int(case), "old_time_s": time_s, "parent": npzs[0], "parent_copies": len(npzs),
                             "event_cells": len(ids), "tip_cells": len(event_tips),
                             "ribbon_cells": len(np.intersect1d(ids, ribbon)),
                             "other_channel_cells": len(np.setdiff1d(np.intersect1d(ids, parent["chan"]), ribbon)),
                             "in_crack_cells": len(np.intersect1d(ids, crack)), "primary_controls": len(pool)})
    return groups, descriptions, dict(stats)


def accumulator_summary(acc: CaseAccumulator, lower: bool = True) -> dict:
    """Preserve full p-value precision and suppress inference below seven cases."""
    out = acc.summary(lower)
    if not acc.obs:
        return out
    cases = sorted(acc.obs)
    obs = np.array([np.mean(acc.obs[c]) for c in cases])
    null = np.vstack([acc.null_sum[c] / acc.n[c] for c in cases])
    diffs = obs - np.median(null, axis=1)
    below, above = int((diffs < 0).sum()), int((diffs > 0).sum())
    out["case_sign_p_two_sided"] = float(binomtest(below, below + above).pvalue) if below + above and len(cases) >= 7 else None
    delta = obs - null.mean(axis=1)
    out["case_wilcoxon_p_two_sided"] = float(wilcoxon(delta, zero_method="wilcox").pvalue) if np.any(delta) and len(cases) >= 7 else None
    out["descriptive_only"] = len(cases) < 7
    out["per_case_full_precision"] = {str(c): {"obs": float(o), "null_mean": float(m), "null_median": float(md)}
                                      for c, o, m, md in zip(cases, obs, null.mean(axis=1), np.median(null, axis=1))}
    return out


def distance_test(groups: list[dict], pool: str, mode: str, rng) -> dict:
    """Use the fixed percentile statistic, 20,000 draws and equal case contributions."""
    acc = CaseAccumulator()
    for parent in groups:
        controls, events = parent[f"{pool}_control"], parent[f"{pool}_event"]
        if len(controls) < 2 or not len(events):
            continue
        k = 1 if mode == "k1" else len(events)
        ranks = percentile(controls, controls)
        draws = ranks[rng.integers(0, len(controls), size=(20000, k))]
        acc.add(parent["case"], float(np.median(percentile(events, controls))), np.median(draws, axis=1), len(events))
    return accumulator_summary(acc)


def curated_check(cells: list[dict], segs: list) -> None:
    """Cross-check nine confirmed contact cells and describe the two true multi-root cells."""
    curated = pd.read_csv(R / "inputs/failure_cells_curated.csv")
    available = {(int(row["case_depth_m"]), row["cell_id"]) for row in cells}
    checks = [{**row, "case_depth_m": int(row["case"].removesuffix("m")),
               "present_in_same_case_cycles": (int(row["case"].removesuffix("m")), int(row["cell_id"])) in available}
              for row in curated[curated.mechanism == "contact_cycle"].to_dict("records")]
    write_csv(OUT / "curated_contact_check.csv", checks)
    candidates = pd.read_csv(R / "outputs/failure_cell_candidates_all.csv")
    roots = []
    for row in curated[curated.mechanism == "true_multi_root"].to_dict("records"):
        found = candidates[(candidates.case == row["case"]) & (candidates.id == row["cell_id"])]
        for candidate in found.to_dict("records"):
            path = Path(candidate["parent_npz"])
            parent = load_full(path)
            case, cell = int(row["case"].removesuffix("m")), int(row["cell_id"])
            depth = case - parent["cc"][cell, 1]
            distance, near = nearest_dist(np.array([depth]), table_interfaces(segs))
            # Full five-category side needs a vertical old tip; no side is invented for another role.
            side = "not_a_vertical_tip_or_direction_unavailable"
            position = np.flatnonzero(parent["tips"] == cell)
            if len(position) and parent["alpha"][position[0]] >= DEG60:
                nx = len(np.unique(parent["cc"][:, 0]))
                if 0 <= cell - nx and cell + nx < len(parent["cc"]):
                    up, down = parent["sd"][cell + nx], parent["sd"][cell - nx]
                    if np.isfinite(up) and np.isfinite(down) and np.sign(up) != np.sign(down):
                        direction = -1 if up > down else 1
                        side = classify_side(np.array([depth]), np.array([direction]),
                                             *row_boundaries(segs, case, parent["cc"][:, 1]))[0]
            roots.append({**row, "parent": str(path), "depth_m": depth, "distance_m": distance[0],
                          "nearest_interface_m": near[0], "side": side})
    write_csv(OUT / "true_multi_root_geometry.csv", roots)
    search = subprocess.run(["rg", "-l", "-i", "multi_root|root_count|roots", str(CAMPAIGN),
              "-g", "*.json", "-g", "*.jsonl", "-g", "*.log", "-g", "*.txt"],
              capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=3600, check=False)
    (OUT / "true_multi_root_search_paths.txt").write_text(search.stdout, encoding="utf-8")
    (OUT / "true_multi_root_search_errors.txt").write_text(search.stderr, encoding="utf-8")
    write_json(OUT / "true_multi_root_scope.json", {"search_return_code": search.returncode,
               "candidate_files": len(search.stdout.splitlines()), "conclusion": "H1不覆盖真多根，样本2个"})


def main() -> None:
    """Execute the independent read-only contact analysis once."""
    configure_logging()
    reserve(OUT)
    files, cells, counts = inventory()
    if counts.get("unresolved_rows", 0) / max(1, counts["parsed_rows"]) > .2:
        raise RuntimeError("More than 20% of contact rows have unresolved mesh; review required")
    segs = merged_segments(LAYERS)
    groups, descriptions, group_counts = parent_groups(cells, segs)
    write_csv(OUT / "event_descriptions.csv", descriptions)
    coverage = collections.defaultdict(lambda: [0, 0])
    for file in files:
        coverage[str(file["case_depth_m"])][0] += file["rows"]
        coverage[str(file["case_depth_m"])][1] += file["exact_parent_rows"]
    write_csv(OUT / "parent_coverage.csv", [{"case": c, "rows": a, "exact_parent_rows": b,
              "discard_fraction": (a-b)/a if a else None} for c, (a, b) in coverage.items()])
    rng = np.random.default_rng(20261105)
    tests = {f"{pool}|{mode}": distance_test(groups, pool, mode, rng)
             for pool in ("primary", "tip") for mode in ("kc", "k1")}
    tests["primary_noab|kc"] = distance_test([g for g in groups if g["case"] not in ABANDONED], "primary", "kc", rng)
    tests["side_exploratory"] = side_test(groups, "any", 10000, rng)
    secondary = ["tip|kc", "primary_noab|kc"]
    for name, adjusted in zip(secondary, holm([tests[n].get("case_sign_p_two_sided") for n in secondary])):
        tests[name]["p_holm_report_only"] = adjusted
    primary = tests["primary|kc"]
    conclusion = ("功效不足，H1不覆盖接触循环" if primary["n_cases"] < 7 else
                  "H1不覆盖接触循环" if primary["direction"] != "closer" else
                  "H1扩展到接触循环" if primary["case_sign_p_two_sided"] < .05 else "方向一致，未确立")
    write_json(OUT / "results_contact.json", {"tests": tests, "counts": counts, "group_counts": group_counts,
               "conclusion": conclusion, "test_unit": "case", "seed": 20261105, "draws": 20000})
    write_csv(OUT / "tests_contact.csv", [{"test": name, **value} for name, value in tests.items() if name != "side_exploratory"])
    curated_check(cells, segs)
    write_table_manifest(OUT)
    logging.getLogger(__name__).info("Contact analysis: %s; %s", conclusion, primary)


if __name__ == "__main__":
    main()
