"""Read actual recovery progress and pressure evidence without importing solver."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}


def tail(path):
    if not path.is_file():
        return None
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 65536))
        lines = stream.read().splitlines()
    for line in reversed(lines):
        try:
            return json.loads(line)
        except (ValueError, UnicodeError):
            pass
    return None


def inspect(run):
    run = run.resolve()
    history = run / "results/history.csv"
    rows = list(csv.DictReader(history.open(encoding="utf-8"))) if history.is_file() else []
    last = rows[-1] if rows else {}
    pressure = tail(run / "capture/accepted_pressure_front.jsonl") or {}
    fields = pressure.get("state", {}).get("fields_on_crack", {})
    rejected = tail(run / "patch_evidence/numerical_guards/pressure_rejections.jsonl")
    implicit = tail(run / "patch_evidence/implicit_front/iterations.jsonl") or {}
    return {
        "run": run.relative_to(ROOT).as_posix(),
        "execution": read(run / "execution.json"),
        "actual_injection_s": last.get("elapsed_from_seed_s"),
        "mass_relative_error": last.get("mass_relative_error"),
        "closed_cells": last.get("n_closed_cells"),
        "min_fluid_pa": fields.get("pFluid", {}).get("min"),
        "pressure_rejection": rejected,
        "accepted_rows": len(rows),
        "last_implicit_event": {k: implicit[k] for k in
            ("attempt", "time_s", "dt_s", "phase", "status", "returned_time_s", "reason") if k in implicit},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "diagnostics/recovery_20261028/pilots_b")
    args = parser.parse_args()
    print(json.dumps({"utc": datetime.now(timezone.utc).isoformat(),
                      "cases": [inspect(p) for p in sorted(args.directory.iterdir()) if p.is_dir()]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
