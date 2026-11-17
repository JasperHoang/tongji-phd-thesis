# -*- coding: utf-8 -*-
"""Read-only: which code produced each of the 51 accepted evidence states?

For every case in the per-depth status CSV this script

  1. walks up from the evidence NPZ to the first directory holding a code-identity
     record (results/run_provenance.json, continuation_manifest.json,
     launch_manifest.json or source_sha256.json),
  2. collects every (python file, sha256) pair in that record, whatever its format,
  3. reduces them to a fingerprint over project .py files (vendored PyFrac excluded,
     its commit recorded separately),
  4. follows continuation_manifest.source back through earlier segments, so a
     trajectory computed by several kernels is visible as a chain of fingerprints,
  5. groups cases by the fingerprint of the segment that wrote the evidence state and
     compares with campaign.json numerical_variant.

No PDE is executed and no input file is modified.

Usage:
  python -I build_kernel_lineage.py --campaign <campaign root> --out-dir <dir>
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import io
import json
import re
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

HEX64 = re.compile(r"^[0-9a-f]{64}$")
RECORDS = ("results/run_provenance.json", "continuation_manifest.json",
           "ancestor_continuation_manifest.json",
           "launch_manifest.json", "results/source_sha256.json", "source_sha256.json")
# A frozen source directory holds the state written by an earlier segment; that
# segment's code record and its own source pointer are in ancestor_continuation_manifest.json.
CONTINUATION = ("continuation_manifest.json", "ancestor_continuation_manifest.json")
# Read only when RECORDS yield no project .py hash. Frozen terminal sources (2052, 2055 m)
# keep their code list in these recovery manifests; the fingerprint is then marked fallback.
FALLBACK_RECORDS = ("diagnostic_ancestry_manifest.json", "recovery_branch_manifest.json",
                    "source_manifest.json")
# Paths under this directory name are evidence copies of code saved by earlier runs, not
# the code the recorded run loaded (2013 / 2025 m manifests list dozens of them).
SNAPSHOT_DIR = "source_snapshot"
MAX_HOPS = 12
MAX_UP = 6


def iter_hashes(obj, key_hint: str = "") -> Iterator[Tuple[str, str]]:
    """Yield (path, sha256) for every python file found anywhere in a JSON object."""
    if isinstance(obj, dict):
        path = obj.get("path") or obj.get("file") or obj.get("source") or obj.get("name")
        sha = obj.get("sha256") or obj.get("sha")
        if isinstance(path, str) and isinstance(sha, str) and HEX64.match(sha):
            yield path, sha
        for k, v in obj.items():
            if isinstance(v, str) and HEX64.match(v) and isinstance(k, str):
                yield k, v
            elif isinstance(v, (dict, list)):
                yield from iter_hashes(v, k)
    elif isinstance(obj, list):
        for v in obj:
            yield from iter_hashes(v, key_hint)


def is_vendor(path: str) -> bool:
    p = path.replace("\\", "/").lower()
    return "/vendor/" in p or "pyfrac-" in p or "/pyfrac/" in p


def is_snapshot_copy(path: str) -> bool:
    return SNAPSHOT_DIR in path.replace("\\", "/").split("/")[:-1]


def fingerprint(pairs: List[Tuple[str, str]]) -> Tuple[str, List[Tuple[str, str]], dict]:
    """Content fingerprint over (basename, sha256) of project .py files.

    Vendored PyFrac and evidence copies under source_snapshot/ are excluded, so the same
    code loaded from two directories gets the same fingerprint. A basename that carries
    more than one sha in one record set is reported, never silently collapsed.
    """
    py = [(p, s) for p, s in pairs if p.lower().endswith(".py") and not is_vendor(p)]
    kept = [(p, s) for p, s in py if not is_snapshot_copy(p)]
    proj = sorted({(Path(p.replace("\\", "/")).name, s) for p, s in kept})
    by_base: Dict[str, set] = collections.defaultdict(set)
    for b, s in proj:
        by_base[b].add(s)
    diag = {"n_snapshot_copies_excluded": len(py) - len(kept),
            "basenames_with_multiple_sha": sorted(b for b, v in by_base.items() if len(v) > 1)}
    digest = hashlib.sha256(json.dumps(proj).encode("utf-8")).hexdigest()[:12] if proj else "none"
    return digest, proj, diag


def find_record_dir(start: Path) -> Optional[Path]:
    for parent in [start] + list(start.parents)[:MAX_UP]:
        if any((parent / r).is_file() for r in RECORDS):
            return parent
    return None


def read_segment(run_dir: Path) -> dict:
    pairs: List[Tuple[str, str]] = []
    meta: Dict[str, object] = {"run_dir": str(run_dir), "records": []}
    for rel in RECORDS:
        f = run_dir / rel
        if not f.is_file():
            continue
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            meta.setdefault("errors", []).append(f"{rel}: {type(error).__name__}")
            continue
        meta["records"].append(rel)
        pairs.extend(iter_hashes(data))
        if rel.endswith("run_provenance.json"):
            meta["solver_commit"] = data.get("solver_commit")
            meta["packages"] = data.get("packages")
        if rel in CONTINUATION and "source" not in meta:
            for k in ("mode", "implementation_variant", "spatial_discretization", "mobility_width",
                      "rate_schedule", "source"):
                if k in data:
                    meta[k] = data[k]
        if rel == "launch_manifest.json":
            for k in ("mode", "scheme", "patch_module", "prefactor"):
                if k in data:
                    meta.setdefault(k, data[k])
    fp, proj, diag = fingerprint(pairs)
    meta["fingerprint_source"] = "primary"
    if not proj:
        for rel in FALLBACK_RECORDS:
            f = run_dir / rel
            if not f.is_file():
                continue
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            meta["records"].append(rel + " (fallback)")
            pairs.extend(iter_hashes(data))
        fp, proj, diag = fingerprint(pairs)
        if proj:
            meta["fingerprint_source"] = "fallback"
            fp = "fb_" + fp
    meta["fingerprint"] = fp
    meta["n_project_py"] = len(proj)
    meta["project_py"] = proj
    meta.update(diag)
    return meta


def follow_chain(evidence: Path) -> List[dict]:
    chain: List[dict] = []
    seen = set()
    cur = find_record_dir(evidence.parent)
    while cur is not None and len(chain) < MAX_HOPS and str(cur) not in seen:
        seen.add(str(cur))
        seg = read_segment(cur)
        chain.append(seg)
        src = seg.get("source")
        if not isinstance(src, str) or not src:
            seg["chain_end"] = "no_source_pointer"
            break
        cur = find_record_dir(Path(src))
        if cur is None:
            seg["chain_end"] = "source_without_record"
        elif str(cur) in seen:
            seg["chain_end"] = "cycle"
        elif len(chain) >= MAX_HOPS:
            seg["chain_end"] = "max_hops"
    return chain


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--reference-depth", type=int, default=2100,
                    help="case whose evidence segment is the comparison baseline (2100 m = native_v11_default_retry8)")
    a = ap.parse_args()

    status_csv = sorted((a.campaign / "独立清单").glob("逐深度注液时长与注液量_*.csv"))[-1]
    rows = list(csv.DictReader(io.open(status_csv, encoding="utf-8-sig")))
    camp = {c["case_id"]: c for c in json.loads((a.campaign / "campaign.json").read_text(encoding="utf-8"))["cases"]}

    cases = []
    for r in rows:
        ev = Path(r["evidence"]) if r["evidence"] else None
        chain = follow_chain(ev) if ev and ev.is_file() else []
        head = chain[0] if chain else {}
        cases.append({
            "depth_m": int(float(r["depth_m"])),
            "case_id": r["case_id"],
            "registered_variant": camp.get(r["case_id"], {}).get("numerical_variant"),
            "tail_rate_m3_min": float(r["tail_rate_m3_min"]),
            "reached_target": int(abs(float(r["added_injection_m3"]) - 3.6) < 1e-6),
            "evidence_fingerprint": head.get("fingerprint", "no_record"),
            "evidence_mode": head.get("mode") or head.get("scheme"),
            "evidence_implementation_variant": head.get("implementation_variant"),
            "evidence_records": "+".join(head.get("records", [])),
            "n_project_py": head.get("n_project_py", 0),
            "solver_commit": next((s.get("solver_commit") for s in chain if s.get("solver_commit")), None),
            "chain_length": len(chain),
            "chain_fingerprints": " > ".join(s["fingerprint"] for s in chain),
            "n_distinct_fingerprints_in_chain": len({s["fingerprint"] for s in chain if s["fingerprint"] != "none"}),
            "evidence_run_dir": head.get("run_dir", ""),
            "fingerprint_source": head.get("fingerprint_source", ""),
            "snapshot_copies_excluded": head.get("n_snapshot_copies_excluded", 0),
            "basenames_with_multiple_sha": " ".join(head.get("basenames_with_multiple_sha", [])),
            "chain_end": chain[-1].get("chain_end", "") if chain else "",
            "chain": chain,
        })

    a.out_dir.mkdir(parents=True, exist_ok=True)
    flat_cols = [k for k in cases[0] if k != "chain"]
    with io.open(a.out_dir / "lineage_cases.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=flat_cols)
        w.writeheader()
        for c in cases:
            w.writerow({k: c[k] for k in flat_cols})

    by_fp: Dict[str, dict] = {}
    for c in cases:
        fp = c["evidence_fingerprint"]
        g = by_fp.setdefault(fp, {"cases": [], "registered_variants": collections.Counter(),
                                  "modes": collections.Counter(), "project_py": None})
        g["cases"].append(c["depth_m"])
        g["registered_variants"][str(c["registered_variant"])] += 1
        g["modes"][str(c["evidence_mode"])] += 1
        if g["project_py"] is None and c["chain"]:
            g["project_py"] = c["chain"][0]["project_py"]

    variant_to_fp: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for c in cases:
        variant_to_fp[str(c["registered_variant"])][c["evidence_fingerprint"]] += 1

    lineage = {
        "status_csv": status_csv.name,
        "n_cases": len(cases),
        "n_distinct_evidence_fingerprints": len(by_fp),
        "cases_without_code_record": [c["depth_m"] for c in cases if c["evidence_fingerprint"] in ("no_record", "none")],
        "cases_with_multi_kernel_chain": [c["depth_m"] for c in cases if c["n_distinct_fingerprints_in_chain"] > 1],
        "cases_with_fallback_fingerprint": [c["depth_m"] for c in cases if c["fingerprint_source"] == "fallback"],
        "chains_ending_at_source_without_record": [c["depth_m"] for c in cases if c["chain_end"] == "source_without_record"],
        "cases_with_basename_multi_sha": [c["depth_m"] for c in cases if c["basenames_with_multiple_sha"]],
        "registered_variant_to_fingerprints": {k: dict(v) for k, v in variant_to_fp.items()},
        "fingerprints": {fp: {"cases": g["cases"], "registered_variants": dict(g["registered_variants"]),
                              "modes": dict(g["modes"]), "project_py": g["project_py"]}
                         for fp, g in sorted(by_fp.items(), key=lambda kv: -len(kv[1]["cases"]))},
        "cases": cases,
        "note": ("Fingerprint = sha256 over sorted (basename, sha256) of non-vendor .py files, excluding "
                 "evidence copies under source_snapshot/, in the "
                 "code-identity record of the run directory that wrote the evidence state. Records differ "
                 "in coverage (some list only entry points), so two fingerprints may share a kernel; "
                 "equal fingerprints do mean identical recorded project code."),
    }
    ref_case = next((c for c in cases if c["depth_m"] == a.reference_depth and c["chain"]), None)
    def sha_sets(proj) -> Dict[str, set]:
        out: Dict[str, set] = collections.defaultdict(set)
        for b, s in (proj or []):
            out[b].add(s)
        return out

    ref_map = sha_sets(ref_case["chain"][0]["project_py"]) if ref_case else {}
    vs_rows = []
    for fp, g in lineage["fingerprints"].items():
        cur = sha_sets(g["project_py"])
        added = sorted(set(cur) - set(ref_map))
        removed = sorted(set(ref_map) - set(cur))
        common = set(cur) & set(ref_map)
        # changed: no sha in common with the reference; ambiguous: several shas, one of them the reference's
        changed = sorted(b for b in common if not (cur[b] & ref_map[b]))
        ambiguous = sorted(b for b in common if (cur[b] & ref_map[b]) and len(cur[b]) > 1)
        g["vs_reference"] = {"added": added, "removed": removed, "changed": changed, "ambiguous": ambiguous}
        vs_rows.append({"fingerprint": fp, "n_cases": len(g["cases"]), "cases": " ".join(map(str, g["cases"])),
                        "modes": "; ".join(g["modes"]), "n_py": len(cur), "n_added": len(added),
                        "n_removed": len(removed), "n_changed": len(changed), "n_ambiguous": len(ambiguous),
                        "added": " ".join(added), "changed": " ".join(changed),
                        "ambiguous": " ".join(ambiguous), "removed": " ".join(removed)})
    lineage["reference"] = {"depth_m": a.reference_depth,
                            "fingerprint": ref_case["evidence_fingerprint"] if ref_case else None,
                            "mode": ref_case["evidence_mode"] if ref_case else None}
    with io.open(a.out_dir / "lineage_vs_reference.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(vs_rows[0].keys()))
        w.writeheader()
        w.writerows(vs_rows)
    (a.out_dir / "lineage.json").write_text(json.dumps(lineage, ensure_ascii=False, indent=1), encoding="utf-8")

    print("cases:", len(cases), " distinct evidence fingerprints:", len(by_fp))
    print("no code record:", lineage["cases_without_code_record"])
    print("multi-kernel chains:", len(lineage["cases_with_multi_kernel_chain"]), lineage["cases_with_multi_kernel_chain"])
    print("fallback fingerprints:", lineage["cases_with_fallback_fingerprint"])
    print("chains ending at a source without code record:", len(lineage["chains_ending_at_source_without_record"]))
    print("cases with a basename carrying >1 sha:", lineage["cases_with_basename_multi_sha"])
    print()
    print("registered variant -> evidence fingerprints")
    for v, cnt in sorted(variant_to_fp.items(), key=lambda kv: -sum(kv[1].values())):
        print("  %-58s %s" % (v, dict(cnt)))
    print()
    print("fingerprint   n   n_py  modes / cases")
    for fp, g in lineage["fingerprints"].items():
        npy = len(g["project_py"] or [])
        print("  %-12s %2d %5d  %s  %s" % (fp, len(g["cases"]), npy, list(g["modes"])[:2], g["cases"][:12]))
    print()
    print("wrote", a.out_dir / "lineage.json", "and lineage_cases.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
