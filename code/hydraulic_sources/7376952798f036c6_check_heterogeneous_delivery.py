"""Read-only artifact checks; delivery success is separate from solver validation."""
from __future__ import annotations

import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

from PIL import Image
from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]
SINGLE = ROOT / "single_fracture"
OUT = SINGLE / "results/notebook31_heterogeneous_comparison_20261004"
REPORT = OUT / "非均质PL3D单缝试算报告.md"
OLD = Path("G:/thesis_code/控缝高P3D模拟器_归并版_2026-06-23/投稿打包_EFM_2026-07-14/EFM/31_Mechanical_Heterogeneity_2026-09-06/runs/primary_v1")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check() -> dict:
    checks, artifacts, links, cases, inputs, code, upstream = {}, [], [], [], [], [], []
    for stem in ["heterogeneous_aperture_comparison", "heterogeneous_a2_geology_front", "heterogeneous_a2_aperture_evolution"]:
        for ext in ["png", "pdf", "svg"]:
            p = OUT / f"{stem}.{ext}"
            record = {"path": str(p), "readable": False}
            try:
                if ext == "png":
                    with Image.open(p) as im:
                        record["size_px"] = list(im.size)
                        im.verify()
                elif ext == "pdf":
                    doc = PdfReader(p)
                    record["pages"] = len(doc.pages)
                    record["first_page_size"] = [float(v) for v in doc.pages[0].mediabox]
                else:
                    ET.parse(p)
                record.update(readable=True, sha256=sha(p))
            except Exception as exc:
                record["error"] = str(exc)
            artifacts.append(record)
    checks["nine_formal_image_exports_readable"] = len(artifacts) == 9 and all(x["readable"] for x in artifacts)

    text = REPORT.read_text(encoding="utf-8-sig")
    stripped = re.sub(r"```.*?```|\$\$.*?\$\$", "", text, flags=re.S)
    for target in re.findall(r"!?\[[^\]\n]*\]\(([^)\n]+)\)", stripped):
        target = target.strip("<>")
        if target.startswith(("https://", "http://")):
            continue
        match = re.search(r":(\d+)$", target)
        line = int(match.group(1)) if match else None
        p = Path(target[:match.start()] if match else target)
        if not p.is_absolute():
            p = REPORT.parent / p
        valid_line = line is None or (p.is_file() and line <= len(p.read_bytes().splitlines()))
        links.append({"target": str(p), "line": line, "exists": p.exists() and valid_line})
    checks["report_local_links_exist"] = bool(links) and all(x["exists"] for x in links)
    checks["report_has_no_pending_placeholder"] = "将在实际完成与检查后补齐" not in text
    checks["report_discloses_full_validation_failures"] = all(x in text for x in ["完整验收未通过", "179.935843638", "8.89%", "残留", "不是支撑剂"])

    for case in ["A0", "A1", "A2", "A2_mirror", "A2_fine", "A2_time_fine", "A2_seed_large"]:
        p = SINGLE / f"results/notebook31_cell_{case}_20261004"
        record = {"case": case, "directory": str(p)}
        try:
            summary, validation = read_json(p / "summary.json"), read_json(p / "validation.json")
            record.update(final_time_s=summary["final"]["time_s"], reached_final_time=summary["reached_final_time"], full_validation_passed=validation["passed"], failure_record_present=(p / "failure.json").exists())
            record["snapshot_checks"] = [{"time_s": s["time_s"], "passed": all(s["checks"].values())} for s in validation["states"]]
            record["seed_checks_passed"] = all(b for k, b in validation["checks"].items() if k.startswith("seed:"))
            record["retained"] = all((p / f).exists() for f in ["config.json", "seed_state.npz", "history.csv", "summary.json", "geology_metadata.json", "validation.json"])
        except Exception as exc:
            record.update(retained=False, error=str(exc))
        cases.append(record)
    checks["all_completed_case_records_retained"] = all(x["retained"] for x in cases)
    checks["main_90s_snapshot_checks_pass"] = all(any(s["time_s"] == 90 and s["passed"] for s in c.get("snapshot_checks", [])) for c in cases[:3])
    checks["main_full_validation_status_is_explicit"] = [c.get("full_validation_passed") for c in cases[:3]] == [True, False, False]
    checks["completed_case_seed_checks_pass_after_source_reference_fix"] = all(c.get("seed_checks_passed", False) for c in cases)
    seed_small = SINGLE / "results/notebook31_cell_A2_seed_small_20261004/failure.json"
    checks["failed_small_seed_record_preserved"] = seed_small.exists()

    material = read_json(SINGLE / "results/notebook31_cell_A2_20261004/geology_metadata.json")
    for rec in material["source_files"]:
        p, q = Path(rec["path"]), OLD / rec["name"]
        current, original = sha(p), sha(q)
        inputs.append({"name": rec["name"], "sha256": current, "matches_record_and_original": current == original == rec["sha256"]})
    checks["four_frozen_inputs_match_old_originals"] = all(x["matches_record_and_original"] for x in inputs)
    provenance = read_json(SINGLE / "results/notebook31_cell_A2_20261004/run_provenance.json")
    for rec in provenance["code_files"]:
        code.append({**rec, "unchanged_since_launch": sha(Path(rec["path"])) == rec["sha256"]})
    checks["numerical_sources_match_launch_provenance"] = all(x["unchanged_since_launch"] for x in code)

    pinned = read_json(SINGLE / "vendor/provenance.json")
    archive = SINGLE / f"vendor/{pinned['source_directory']}.zip"
    checks["vendor_archive_hash_matches"] = sha(archive) == pinned["archive_sha256"]
    with ZipFile(archive) as z:
        for name in z.namelist():
            if not name.endswith(".py"):
                continue
            rel = Path(*name.split("/")[1:])
            local = SINGLE / "vendor" / pinned["source_directory"] / rel
            upstream.append({"file": str(rel), "unchanged": local.exists() and local.read_bytes() == z.read(name)})
    checks["pinned_upstream_python_sources_unchanged"] = bool(upstream) and all(x["unchanged"] for x in upstream)

    metadata = read_json(OUT / "heterogeneous_plot_metadata.json")
    checks["formal_figures_use_90s"] = metadata["comparison_time_s"] == 90
    audit = read_json(OUT / "residual_state_audit.json")
    checks["residual_audit_has_no_pending_cases"] = not audit["pending_cases"]
    for name in ["mirror_comparison.json", "time_comparison.json", "seed_comparison.json", "grid_comparison.json"]:
        p = OUT / name
        checks[f"comparison_record:{name}"] = p.exists() and read_json(p).get("comparison_completed", False)
    return {
        "scope": "Artifact delivery/readability/source integrity only; this does not certify complete physical or numerical validation.",
        "delivery_all_pass": all(checks.values()),
        "full_run_validation_all_pass": all(c.get("full_validation_passed", False) for c in cases),
        "checks": checks, "case_validation_outcomes": cases, "artifacts": artifacts,
        "report_local_links": links, "frozen_inputs": inputs, "numerical_code": code,
        "upstream_python_file_count": len(upstream), "upstream_sources": upstream,
        "report_sha256": sha(REPORT),
    }


if __name__ == "__main__":
    result = check()
    (OUT / "交付检查.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ["delivery_all_pass", "full_run_validation_all_pass", "checks"]}, ensure_ascii=True))
    raise SystemExit(0 if result["delivery_all_pass"] else 1)
