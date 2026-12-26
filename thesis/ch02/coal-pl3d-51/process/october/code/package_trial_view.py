"""Make a derived trial viewer self-contained without changing its solver files.

Copy raw/download assets into view_root and replace only the derived summary
paths. The original trial configurations, results, histories and archives stay
byte-identical. Run this after the trial renderer and before build_site.py.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def inside(root: Path, path: Path) -> bool:
    return path.resolve().is_relative_to(root.resolve())


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def package_view(root: Path, view_root: Path) -> dict[str, Any]:
    root, view_root = root.resolve(), view_root.resolve()
    if root == view_root or not inside(root, view_root):
        raise ValueError("A separate derived view folder inside the delivery is required")
    summary_path = view_root / "summary.json"
    csv_path = view_root / "summary.csv"
    document = json.loads(summary_path.read_text(encoding="utf-8-sig"))
    before_summary_hash = sha256(summary_path)
    mappings: list[dict[str, Any]] = []
    copied: dict[Path, tuple[str, Path]] = {}
    original_hashes: dict[Path, str] = {}

    def copy_asset(value: Any, destination_dir: Path, scope: str, field: str) -> str | None:
        if value in (None, ""):
            return None
        source = Path(str(value))
        source = source.resolve() if source.is_absolute() else (view_root / source).resolve()
        if not inside(root, source) or not source.is_file():
            raise ValueError(f"Asset is absent or outside the delivery: {scope}:{field}:{value}")
        before_hash = sha256(source)
        original_hashes[source] = before_hash
        if inside(view_root, source):
            destination = source
            relative = source.relative_to(view_root).as_posix()
            copied_now = False
        elif source in copied:
            relative, destination = copied[source]
            copied_now = False
        else:
            destination = destination_dir / source.name
            if not inside(view_root, destination):
                raise ValueError("Unexpected copy destination outside the view")
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                if sha256(destination) != before_hash:
                    raise ValueError(f"Existing copied asset differs; render/package into a fresh view: {destination}")
                copied_now = False
            else:
                temporary = destination.with_suffix(destination.suffix + ".copy.tmp")
                shutil.copy2(source, temporary)
                if sha256(temporary) != before_hash:
                    raise RuntimeError(f"Byte-copy validation failed: {source}")
                temporary.replace(destination)
                copied_now = True
            relative = destination.relative_to(view_root).as_posix()
            copied[source] = (relative, destination)
        if sha256(source) != before_hash or sha256(destination) != before_hash:
            raise RuntimeError(f"Source changed during packaging: {source}")
        mappings.append({"scope": scope, "field": field, "original_path": str(value),
                         "resolved_source": str(source), "source_relative_to_delivery": source.relative_to(root).as_posix(),
                         "view_path": relative, "sha256": before_hash, "bytes": source.stat().st_size,
                         "copied_this_run": copied_now})
        return relative

    metadata = document.get("metadata", {})
    for field in ("source_model", "layer_table_csv"):
        if metadata.get(field):
            old = metadata[field]
            rewritten = copy_asset(old, view_root / "inputs", "metadata", field)
            if rewritten != old:
                metadata.setdefault("original_asset_paths", {})[field] = old
            metadata[field] = rewritten
    for row in document.get("cases", []):
        case_id = str(row.get("case_id", ""))
        if not re.fullmatch(r"[A-Za-z0-9_-]+", case_id):
            raise ValueError(f"Invalid case identifier: {case_id!r}")
        destination = view_root / "data" / case_id
        for field in ("raw_npz", "config", "history_csv", "validation_json"):
            old = row.get(field)
            if not old:
                continue
            rewritten = copy_asset(old, destination, case_id, field)
            if rewritten != old:
                row.setdefault("original_asset_paths", {})[field] = old
            row[field] = rewritten
        for index, frame in enumerate(row.get("snapshots", [])):
            old = frame.get("raw_npz")
            if old:
                rewritten = copy_asset(old, destination, case_id, f"snapshots[{index}].raw_npz")
                if rewritten != old:
                    frame.setdefault("original_raw_npz", old)
                frame["raw_npz"] = rewritten
        # Already-rendered pictures and cell CSVs must remain local too.
        for field in ("figure", "all_cells_csv"):
            if row.get(field):
                target = (view_root / row[field]).resolve()
                if not inside(view_root, target) or not target.is_file():
                    raise ValueError(f"Derived viewer asset is absent or not local: {case_id}:{field}")
        for frame in row.get("snapshots", []):
            if frame.get("figure"):
                target = (view_root / frame["figure"]).resolve()
                if not inside(view_root, target) or not target.is_file():
                    raise ValueError(f"Snapshot image is absent or not local: {case_id}")
    for path, digest in original_hashes.items():
        if sha256(path) != digest:
            raise RuntimeError(f"An original asset changed: {path}")
    metadata["download_assets_packaged"] = True
    metadata["asset_path_note"] = "Download paths point inside this derived view. Original sources were copied byte-for-byte and are listed in verification/asset_copy_manifest.json."
    save_json(summary_path, document)
    # Keep the renderer's column order and update only scalar path values.
    import csv
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = list(reader.fieldnames or [])
        csv_rows = list(reader)
    by_id = {str(row["case_id"]): row for row in document["cases"]}
    for row in csv_rows:
        updated = by_id[str(row["case_id"])]
        for field in ("raw_npz", "config", "history_csv", "validation_json"):
            if field in row:
                row[field] = updated.get(field) or ""
    temporary_csv = csv_path.with_suffix(csv_path.suffix + ".tmp")
    with temporary_csv.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(csv_rows)
    temporary_csv.replace(csv_path)
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "delivery_root": str(root),
              "view_root": str(view_root), "scope": "Byte-identical copies and derived viewer path rewrite only; no PDE or original result mutation",
              "passed": True, "case_count": len(document.get("cases", [])),
              "asset_references": len(mappings), "unique_original_assets": len(original_hashes),
              "files_copied_this_run": sum(item["copied_this_run"] for item in mappings),
              "all_original_assets_unchanged": True, "original_source_summary_unchanged": True,
              "derived_summary_hash_before": before_summary_hash, "derived_summary_hash_after": sha256(summary_path),
              "mappings": mappings}
    save_json(view_root / "verification/asset_copy_manifest.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--view-root", type=Path, default=Path("rate_trials_v11/rendered"))
    args = parser.parse_args()
    view_root = args.view_root if args.view_root.is_absolute() else args.root / args.view_root
    report = package_view(args.root, view_root)
    print(json.dumps({key: report[key] for key in ("passed", "case_count", "asset_references", "unique_original_assets", "files_copied_this_run", "all_original_assets_unchanged")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
