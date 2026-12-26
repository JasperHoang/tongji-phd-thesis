"""Publish new saved PL3D fields to the offline atlas while the batch runs."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "missing"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def signature(root: Path, *, include_history: bool = False) -> str:
    campaign = root / "campaign.json"
    document = json.loads(campaign.read_text(encoding="utf-8"))
    parts = [("campaign", digest(campaign))]
    for case in document["cases"]:
        run = root / case["run_directory"]
        paths = list((run / "results").glob("state_*.npz"))
        paths += [run / "results" / name for name in ("seed_state.npz", "last_accepted_state.npz", "summary.json", "validation.json", "failure.json")]
        paths += [run / name for name in ("execution.json", "child_execution.json", "adapter_status.json", "coal_adapter_error.json", "pressure_risk.json")]
        if include_history:
            paths.append(run / "results/history.csv")
        for path in paths:
            if path.is_file():
                stat = path.stat()
                parts.append((path.relative_to(root).as_posix(), stat.st_size, stat.st_mtime_ns))
    for folder in (root / "depth_sweep", root / "composite_figure" / "outputs"):
        if folder.exists():
            for path in folder.glob("*"):
                if path.is_file() and path.suffix.lower() in {".gif", ".png", ".svg", ".pdf", ".html"}:
                    stat = path.stat()
                    parts.append((path.relative_to(root).as_posix(), stat.st_size, stat.st_mtime_ns))
    for name in ("render_results.py", "fracture_geometry.py", "build_site.py"):
        parts.append((name, digest(root / "code" / name)))
    return hashlib.sha256(json.dumps(sorted(parts), ensure_ascii=False).encode("utf-8")).hexdigest()


def publish_revision(root: Path, revision: str, active: bool, counts: dict) -> None:
    payload = {"revision": revision, "active": active, "updated_utc": utc_now(), "counts": counts}
    target = root / "live_revision.js"
    temporary = root / "live_revision.js.tmp"
    temporary.write_text("window.__coalLiveRevision && window.__coalLiveRevision(" +
                         json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + ");\n", encoding="utf-8")
    temporary.replace(target)


def generate(root: Path, *, active: bool, snapshots: bool, summary_only: bool = False) -> dict:
    sys.path.insert(0, str(root / "code")) if str(root / "code") not in sys.path else None
    import render_results
    import build_site
    import fracture_geometry
    # Reload only between complete generations; no function is changed mid-frame.
    importlib.reload(fracture_geometry)
    render_results = importlib.reload(render_results)
    build_site = importlib.reload(build_site)
    render_results.style()
    result = render_results.render_campaign(root, root / "campaign.json", summary_only=summary_only, snapshots=snapshots)
    summary_path = root / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    revision = hashlib.sha256(summary_path.read_bytes()).hexdigest()[:20]
    summary["metadata"].update(live_revision=revision, live_updates_active=active,
                               live_poll_seconds=10, live_updated_utc=utc_now(),
                               live_note="Images update only from real newly saved solver fields; no interpolated PDE states.")
    write_json(summary_path, summary)
    site = build_site.build_site(root, summary_path)
    counts = summary["metadata"].get("counts", {})
    publish_revision(root, revision, active, counts)
    return {"revision": revision, "counts": counts, "case_count": len(summary["cases"]),
            "missing_links": site.get("missing_referenced_files", []), "rendered": bool(result),
            "generation_kind": "progress_scalars_only" if summary_only else "new_saved_fields_and_figures"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--interval", type=float, default=20.)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--snapshots", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    stop = root / "live_update.stop"
    pause = root / "live_update.pause"
    state_path = root / "verification/live_updates_status.json"
    last = None
    last_fields = None
    generated = 0
    last_result = None
    while not stop.exists():
        started = time.monotonic()
        if pause.exists():
            write_json(state_path, {"status": "paused", "updated_utc": utc_now(),
                                    "generation_count": generated, **(last_result or {})})
            time.sleep(min(2., args.interval))
            continue
        try:
            current = signature(root, include_history=True)
            fields = signature(root)
            if current != last or args.once:
                result = generate(root, active=not args.once, snapshots=args.snapshots,
                                  summary_only=last_fields is not None and fields == last_fields)
                generated += 1
                last_result = result
                last = current
                last_fields = fields
                status = {"status": "watching" if not args.once else "once_complete", "updated_utc": utc_now(),
                          "generation_count": generated, **result}
                write_json(state_path, status)
                print(json.dumps({"event": "page_updated", **status}, ensure_ascii=False), flush=True)
            elif last_result is not None:
                # A heartbeat is distinct from a new scientific image/revision.
                publish_revision(root, last_result["revision"], True, last_result["counts"])
                write_json(state_path, {"status": "watching", "updated_utc": utc_now(),
                                        "generation_count": generated, "heartbeat_only": True,
                                        **last_result})
        except Exception as error:
            write_json(state_path, {"status": "retry_after_error", "updated_utc": utc_now(),
                                    "error": str(error), "traceback": traceback.format_exc(),
                                    "generation_count": generated})
            print(json.dumps({"event": "update_error", "error": str(error)}, ensure_ascii=False), flush=True)
        if args.once:
            break
        time.sleep(max(1., args.interval - (time.monotonic() - started)))
    if stop.exists():
        try:
            document = json.loads((root / "summary.json").read_text(encoding="utf-8"))
            document["metadata"]["live_updates_active"] = False
            write_json(root / "summary.json", document)
            import build_site
            build_site.build_site(root, root / "summary.json")
            publish_revision(root, document["metadata"].get("live_revision", "stopped"), False,
                             document["metadata"].get("counts", {}))
        except Exception:
            traceback.print_exc()
        write_json(state_path, {"status": "stopped", "updated_utc": utc_now(), "generation_count": generated})


if __name__ == "__main__":
    main()
