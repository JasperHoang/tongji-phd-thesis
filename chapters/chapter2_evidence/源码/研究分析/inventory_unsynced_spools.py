"""Inventory pressure-supply evidence that never reached the event table (read-only), v2.

Background. `EvidenceSpool` (campaign `code/ssd_v15/evidence_spool.py`) writes diagnostics
to `SSD_ROOT/<sha256(str(final))[:12]>_<uuid12>/` and, on a normal exit, copies them to the
run's `patch_evidence/` and sets `sync_finished = true` in `ssd_spool.json`. A killed or
timed-out run leaves `sync_finished = false` and its logs only on the SSD.
`build_event_table.py` reads run directories only, so those logs are not in
`events/log_files.csv` or `events.parquet`.

What counts as a candidate stage log (`pressure_supply/iterations.jsonl` in a stage):
  * the stage is owned by a campaign run: referenced by that run's `ssd_spool.json`, or
    unreferenced but its 12-character identity prefix matches a campaign spool directory.
    The second case recovers stages whose `ssd_spool.json` is unreadable (in this campaign:
    `runs_coupled_v18/z1974_to120`, where the sync wrote NUL bytes over both the mapping and
    the final log) and, in principle, earlier attempts whose mapping a later `EvidenceSpool()`
    in the same directory overwrote. A stage referenced by several spools (a copied
    `ssd_spool.json`) belongs to the one whose directory has its identity prefix; conflicts
    are listed in the summary;
  * and the run's final supply log is missing or differs line by line from the stage log.
Stages referenced from the research directory (batch A replays) are not candidates.
A run directory later reused by a different run would silently inherit the old stages.

Novel content. Lines are normalized (`spool_log_overlap`). Each candidate's longest
shared prefix with any indexed log, or with a longer candidate, is removed; the rest is
`novel`. Overlap that is not a prefix (the same lines in the middle of another log) is not
detected.

Usage:
    PY -I -B scripts/inventory_unsynced_spools.py <campaign> <research_dir> --output <csv>
        [--stage-root DIR] [--archive DIR]
`--output` and `--archive` must be new paths under the research directory; nothing is
written under the campaign or the stage root. A `<output>.summary.json` is written beside
the CSV. `--archive` copies every candidate with novel lines (whole file) and verifies
source and copy hashes; it is built in `<DIR>.partial` and renamed when complete.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import resolve_run_compat
import spool_log_overlap as overlap

logger = logging.getLogger(__name__)
SSD_ROOT = Path(r"C:\Users\CJHoang\.codex\visualizations\2026\10\27"
                r"\01a17cf0-de28-79f3-aa3f-7e6f01d3e2cb\coal_pl3d_evidence_spool")
SUPPLY_LOG = Path("pressure_supply/iterations.jsonl")
FIELDS = ("stage", "stage_owner", "spool", "spool_readable", "sync_finished", "run_dir", "case_depth_m",
          "kernel_fingerprint", "run_dir_in_log_index", "timed_out", "finished", "saved_states",
          "final_log_state", "stage_log", "bytes", "sha256", "lines", "nul_lines", "bad_rows",
          "covered_lines", "overlap_relation", "overlap_with", "novel_lines", "novel_infeasible_rows",
          "novel_new_negative_rows", "novel_failure_rows", "first_event_old_time_s", "first_event_kinds",
          "first_event_ids", "source_type")


def sha256_file(path: Path) -> str:
    """SHA-256 of the file bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def identity(final: Path) -> str:
    """Stage-name prefix that `EvidenceSpool` derives from its final directory."""
    return hashlib.sha256(str(final).encode("utf-8")).hexdigest()[:12]


def read_json_dict(path: Path) -> dict | None:
    """Parse a JSON object (BOM tolerant); None when missing or unreadable (for example NUL-filled)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def find_spools(root: Path) -> list[Path]:
    """All `ssd_spool.json` under root; walk errors are fatal so nothing is skipped silently."""
    def fail(error: OSError) -> None:
        raise error
    return sorted(Path(d) / "ssd_spool.json" for d, _, files in os.walk(root, onerror=fail)
                  if "ssd_spool.json" in files)


def ensure_new_under(path: Path, research: Path, forbidden: list[Path]) -> Path:
    """Resolve an output path; it must be new, inside research, outside every forbidden root."""
    path = path.resolve()
    if not path.is_relative_to(research) or any(path.is_relative_to(f) for f in forbidden):
        raise ValueError(f"{path} must be inside {research} and outside {forbidden}")
    siblings = (path, Path(str(path) + ".partial"), Path(str(path) + ".summary.json"))
    if any(p.exists() for p in siblings):
        raise FileExistsError(path)
    return path


def pick_owner(stage_name: str, entries: list[dict]) -> tuple[dict | None, dict | None]:
    """Owner of a stage referenced by one or more spools, and a conflict record if several.

    `EvidenceSpool` names the stage after its own final directory, so the owner is the spool
    whose directory has the stage's identity prefix. A copied `ssd_spool.json` elsewhere
    (for example under `a211/sources/`) points at the same stage but is not the owner.
    """
    if len(entries) == 1:
        return entries[0], None
    prefix = stage_name.split("_")[0]
    native = [e for e in entries if identity(e["spool"].parent.resolve()) == prefix]
    chosen = native[0] if len(native) == 1 else None
    return chosen, {"stage": stage_name, "spools": [str(e["spool"]) for e in entries],
                    "owner": str(chosen["spool"]) if chosen else ""}


def map_stages(campaign: Path, research: Path, stage_root: Path) -> tuple[list[dict], dict]:
    """Assign every stage directory to its owner spool; report unreadable, conflicting and unknown ones."""
    references: dict[str, list[dict]] = {}
    by_identity: dict[str, Path] = {}
    unreadable: list[str] = []
    for owner, root in (("campaign", campaign), ("research", research)):
        for spool_path in find_spools(root):
            final = spool_path.parent.resolve()
            if owner == "campaign":
                by_identity.setdefault(identity(final), spool_path)
            data = read_json_dict(spool_path)
            if data is None:
                unreadable.append(str(spool_path))
                continue
            stage = Path(str(data.get("SSD_stage", ""))).name
            references.setdefault(stage, []).append({"owner": owner, "spool": spool_path, "data": data})
    stages, unknown, conflicts = [], [], []
    for stage in sorted(p for p in stage_root.iterdir() if p.is_dir()):
        entries = references.get(stage.name)
        if entries is not None:
            entry, conflict = pick_owner(stage.name, entries)
            if conflict is not None:
                conflicts.append(conflict)
            if entry is None:
                raise RuntimeError(f"no unique owner for stage {stage.name}: {conflict}")
            if entry["owner"] == "campaign":
                stages.append({"stage": stage, "spool": entry["spool"], "data": entry["data"],
                               "stage_owner": "referenced"})
            continue
        spool_path = by_identity.get(stage.name.split("_")[0])
        if spool_path is None:
            unknown.append({"stage": stage.name, "supply_log": (stage / SUPPLY_LOG).is_file(),
                            "entries": sorted(p.name for p in stage.iterdir())})
            continue
        stages.append({"stage": stage, "spool": spool_path, "data": read_json_dict(spool_path),
                       "stage_owner": "unreferenced_same_final"})
    return stages, {"unreadable_spools": unreadable, "unknown_stages": unknown, "owner_conflicts": conflicts,
                    "stages_total": sum(1 for p in stage_root.iterdir() if p.is_dir())}


def indexed_scans(campaign: Path, research: Path) -> dict[str, overlap.LogScan]:
    """Normalized line hashes of every log in `log_files.csv`, keyed by campaign-relative path."""
    scans = {}
    with (research / "events/log_files.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("path"):
                rel = row["path"].replace("\\", "/")
                scans[rel] = overlap.scan_log(campaign / rel, hashes_only=True)
    return scans


def final_log_state(stage_log: Path, final_log: Path) -> str:
    """`missing`, `identical` (same bytes or same normalized lines) or `differs`."""
    if not final_log.is_file():
        return "missing"
    if sha256_file(final_log) == sha256_file(stage_log):
        return "identical"
    same = overlap.scan_log(final_log, True).line_hashes == overlap.scan_log(stage_log, True).line_hashes
    return "identical" if same else "differs"


def describe(item: dict, campaign: Path, indexed_paths: set[str]) -> dict[str, object] | None:
    """Row for one stage log, or None when the stage has no supply log or matches its final log."""
    stage, spool_path, data = item["stage"], item["spool"], item["data"]
    stage_log = stage / SUPPLY_LOG
    if not stage_log.is_file():
        return None
    final_log = spool_path.parent / SUPPLY_LOG
    final_state = final_log_state(stage_log, final_log)
    if final_state == "identical":
        return None
    scan = overlap.scan_log(stage_log)
    info = resolve_run_compat.resolve_run(final_log, campaign)
    run_dir = info["run_dir"] or spool_path.parent.parent
    rel = run_dir.relative_to(campaign).as_posix() if run_dir.is_relative_to(campaign) else str(run_dir)
    mesh = info["mesh"] or {}
    depth = mesh.get("case_depth_m", "")
    if depth == "" and (match := re.search(r"z(\d{4})", rel)):
        depth = float(match.group(1))
    execution = read_json_dict(run_dir / "execution.json") or {}
    referenced = item["stage_owner"] == "referenced"
    prefix = rel.casefold().rstrip("/") + "/"
    row: dict[str, object] = {
        "stage": stage.name, "stage_owner": item["stage_owner"], "spool": spool_path.relative_to(campaign).as_posix(),
        "spool_readable": data is not None,
        # For an unreferenced stage the mapping describes a later attempt, so its flag is not reported.
        "sync_finished": data.get("sync_finished", "") if referenced and data is not None else "",
        "run_dir": rel, "case_depth_m": depth, "kernel_fingerprint": info["kernel_fingerprint"],
        "run_dir_in_log_index": any(p.startswith(prefix) for p in indexed_paths),
        "timed_out": execution.get("timed_out", ""),
        "finished": "finished_utc" in execution,
        "saved_states": len(list((run_dir / "capture/accepted_states").glob("*.npz"))),
        "final_log_state": final_state, "stage_log": str(stage_log), "bytes": stage_log.stat().st_size,
        "sha256": sha256_file(stage_log), "lines": len(scan), "nul_lines": scan.nul_lines,
        "bad_rows": scan.bad_rows, "source_type": "campaign_log",
    }
    row["_scan"] = scan
    return row


def inventory(campaign: Path, research: Path, stage_root: Path) -> tuple[list[dict], dict]:
    """Candidate rows with novel-line counts, plus a summary of everything excluded."""
    stages, summary = map_stages(campaign, research, stage_root)
    references = indexed_scans(campaign, research)
    indexed_paths = {p.casefold() for p in references}
    rows = [r for r in (describe(item, campaign, indexed_paths) for item in stages) if r is not None]
    candidates = {str(r["stage"]): r["_scan"] for r in rows}
    order = sorted(candidates, key=lambda k: (-len(candidates[k]), k))
    assigned = overlap.assign_overlap(candidates, references, order)
    for row in rows:
        scan, found = row.pop("_scan"), assigned[str(row["stage"])]
        start = int(found["novel_from_line"])
        novel = overlap.counts_from(scan, start)
        row.update(covered_lines=found["covered_lines"], overlap_relation=found["overlap_relation"],
                   overlap_with=found["overlap_with"], novel_lines=novel["rows"],
                   novel_infeasible_rows=novel["infeasible_rows"], novel_new_negative_rows=novel["new_negative_rows"],
                   novel_failure_rows=novel["failure_rows"])
        # First event over the novel lines only: the covered prefix is already in the event table.
        row.update(overlap.first_event(scan, start))
    summary.update(stages_owned_by_campaign=len(stages), candidate_logs=len(rows), indexed_logs=len(references))
    return rows, summary


def archive(rows: list[dict], target: Path) -> int:
    """Copy candidates with novel lines; verify source and copy hashes; rename when complete."""
    partial = Path(str(target) + ".partial")
    partial.mkdir(parents=True, exist_ok=False)
    manifest = []
    for number, row in enumerate(r for r in rows if int(r["novel_lines"]) > 0):
        source = Path(str(row["stage_log"]))
        name = f"{number:03d}_{re.sub(r'[^A-Za-z0-9_-]+', '_', str(row['run_dir']))[:60]}.jsonl"
        shutil.copy2(source, partial / name)
        if not sha256_file(partial / name) == sha256_file(source) == row["sha256"]:
            raise RuntimeError(f"hash mismatch while archiving {source}")
        manifest.append({"archive_file": name, "stage": row["stage"], "run_dir": row["run_dir"],
                         "sha256": row["sha256"], "lines": row["lines"], "novel_from_line": row["covered_lines"],
                         "novel_lines": row["novel_lines"], "source_type": row["source_type"]})
    with (partial / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(manifest[0]) if manifest else ["archive_file"])
        writer.writeheader()
        writer.writerows(manifest)
    partial.rename(target)
    return len(manifest)


def report(rows: list[dict], summary: dict) -> dict:
    """Headline counts for the log and the summary JSON."""
    novel = [r for r in rows if int(r["novel_lines"]) > 0]
    summary.update(
        candidates_by_relation=dict(sorted(Counter(str(r["overlap_relation"]) for r in rows).items())),
        candidates_by_owner=dict(Counter(str(r["stage_owner"]) for r in rows)),
        candidates_by_final_log=dict(Counter(str(r["final_log_state"]) for r in rows)),
        logs_with_novel_lines=len(novel), logs_with_novel_failures=sum(int(r["novel_failure_rows"]) > 0 for r in novel),
        novel_lines=sum(int(r["novel_lines"]) for r in novel),
        # A row can carry both kinds: report failure rows directly, never as infeasible + new_negative.
        novel_failure_rows=sum(int(r["novel_failure_rows"]) for r in novel),
        novel_infeasible_rows=sum(int(r["novel_infeasible_rows"]) for r in novel),
        novel_new_negative_rows=sum(int(r["novel_new_negative_rows"]) for r in novel),
        case_depths_with_novel_failures=sorted({r["case_depth_m"] for r in novel
                                                if int(r["novel_failure_rows"]) and r["case_depth_m"] != ""}),
        logs_without_depth=sum(r["case_depth_m"] == "" for r in novel))
    return summary


def main() -> None:
    """Write the inventory CSV and summary; optionally archive the logs with novel lines."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("campaign", type=Path)
    parser.add_argument("research", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage-root", type=Path, default=SSD_ROOT)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    campaign, research, stage_root = args.campaign.resolve(), args.research.resolve(), args.stage_root.resolve()
    if research.is_relative_to(campaign) or research.is_relative_to(stage_root):
        raise ValueError("the research directory must be outside the campaign and the stage root")
    forbidden = [campaign, stage_root]
    output = ensure_new_under(args.output, research, forbidden)
    target = ensure_new_under(args.archive, research, forbidden) if args.archive else None
    rows, summary = inventory(campaign, research, stage_root)
    with output.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summary = report(rows, summary)
    if target is not None:
        summary["archived_logs"] = archive(rows, target)
        summary["archive"] = str(target)
    Path(str(output) + ".summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    logger.info(json.dumps({k: v for k, v in summary.items() if k != "unknown_stages"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
