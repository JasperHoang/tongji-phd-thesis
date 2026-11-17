"""Claim and execute one already-frozen pilot production job, without overwrites."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True)
    parser.add_argument("--mode", required=True, choices=("actual", "infinite"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.threads <= 8:
        raise ValueError("Declared worker limit is 1 to 8 threads")
    for key in ("MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = str(args.threads)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    freeze_path = ROOT / "predictions/prediction_freeze.json"
    frozen = json.loads(freeze_path.read_text("utf-8"))
    if args.case not in {row["case_id"] for row in frozen["cases"]}:
        raise ValueError("Case is outside the prospectively frozen cohort")
    sys.path.insert(0, str(ROOT / "code/productivity"))
    from dataclasses import replace
    from config import Config
    from run_productivity import CODE, run_name, run_one
    cfg = replace(Config(), mode=args.mode)
    folder = ROOT / "productivity" / run_name(args.case, 1, cfg)
    folder.mkdir(parents=True, exist_ok=False)
    manifest = {"case": args.case, "mode": args.mode,
                "started_utc": datetime.now(timezone.utc).isoformat(),
                "prediction_freeze_sha256": sha(freeze_path),
                "threads": args.threads, "physical_parameters_changed": False,
                "code_sha256": {name: sha(ROOT / "code/productivity" / name) for name in CODE}}
    (folder / "execution_launch.json").write_text(json.dumps(manifest, indent=2), "utf-8")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        row = run_one(args.case, 1, cfg, ROOT / "productivity", ROOT / "transport")
        result = json.loads((folder / "summary.json").read_text("utf-8"))
        if manifest["code_sha256"] != result["code_sha256"]:
            raise RuntimeError("Production code changed during execution")
        (folder / "execution_result.json").write_text(json.dumps(row, ensure_ascii=False, indent=2), "utf-8")
    except BaseException as error:
        (folder / "execution_failure.json").write_text(json.dumps(
            {"error": str(error), "traceback": traceback.format_exc()}, ensure_ascii=False, indent=2), "utf-8")
        raise


if __name__ == "__main__":
    main()
