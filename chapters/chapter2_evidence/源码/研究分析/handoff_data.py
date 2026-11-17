"""Shared read-only data and exact-statistics utilities for the H1/H2 handoff.

This module is for analyses only. Solver launchers must not import it because it
loads numpy and scipy. Every output helper adds explicit provenance. Missing or
non-finite scientific values remain missing rather than being imputed.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import logging
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import numpy as np
import pandas as pd
from interface_tests_v2 import (
    classify_side,  # noqa: F401 - shared public alias, identity is tested
)
from scipy.stats import binomtest, wilcoxon

R = SCRIPTS.parent
CAMPAIGN = R.parent / "16_煤层PL3D_150m_3m_180s_20261027"
LAYERS = CAMPAIGN / "inputs/regional_context_layers_150m.csv"
HANDOFF = R / "handoff_H1H2"
ABANDONED = frozenset({1977, 2013, 2025, 2031, 2046, 2073})


def read_json(path: Path) -> dict | list:
    """Read required JSON, raising on missing or malformed evidence."""
    return json.loads(path.read_text(encoding="utf-8-sig"))


def json_safe(value: object) -> object:
    """Represent undefined floating quantities as null in strict JSON."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, set)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, value: dict, source_type: str = "derived") -> None:
    """Write a task-owned strict JSON report with its provenance."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe({"source_type": source_type, **value}),
                               ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path: Path, rows: list[dict], source_type: str = "derived") -> None:
    """Write rows, retaining explicit per-row source types when already supplied."""
    path.parent.mkdir(parents=True, exist_ok=True)
    values = [{"source_type": source_type, **row} for row in rows]
    fields = list(dict.fromkeys(key for row in values for key in row)) or ["source_type"]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(values)


def read_records(path: Path, stats: collections.Counter | None = None):
    """Yield numbered JSON objects, counting malformed and NUL-only log lines."""
    counts = stats if stats is not None else collections.Counter()
    with path.open(encoding="utf-8", errors="replace") as stream:
        for number, raw in enumerate(stream, 1):
            text = raw.strip("\x00 \r\n")
            if not text:
                counts["empty_lines"] += 1
                continue
            counts["lines"] += 1
            try:
                value = json.loads(text)
            except json.JSONDecodeError:
                counts["bad_lines"] += 1
                continue
            if not isinstance(value, dict):
                counts["bad_lines"] += 1
                continue
            yield number, value


def sha256(path: Path) -> str:
    """Hash a file by streaming, without loading large evidence into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def scalar_value(record: dict) -> float:
    """Decode a scalar from the full-state schema's exact hexadecimal format."""
    if record.get("kind") == "float":
        return float.fromhex(record["hex"])
    if "value" in record:
        return float(record["value"])
    raise ValueError(f"Unsupported scalar schema: {record}")


def state_arrays(path: Path, names: tuple[str, ...]) -> tuple[dict, dict]:
    """Read selected NPZ attributes and schema; never unpickle solver objects."""
    schema = read_json(path.with_name(path.stem + "_schema.json"))
    at = schema["attributes"]
    result = {}
    with np.load(path, allow_pickle=False) as z:
        for name in names:
            field = at
            for part in name.split("."):
                field = field[part] if part == name.split(".")[0] else field["attributes"][part]
            result[name] = np.array(z[field["key"]], copy=True)
    return result, schema


def state_time(path: Path) -> float:
    """Read the accepted state's actual time without constructing a fracture."""
    schema = read_json(path.with_name(path.stem + "_schema.json"))
    return scalar_value(schema["attributes"]["time"])


def first_failures(rows: list[dict]) -> list[tuple[dict, set[int]]]:
    """Count each failing cell at its first occurrence, including unusable rows."""
    seen: set[int] = set()
    result = []
    for entry in rows:
        row = entry.get("row", entry)
        failures = set(map(int, (row.get("new_negative_ids") or []) +
                           (row.get("infeasible_storage_ids") or [])))
        first = failures - seen
        seen.update(failures)
        if first:
            result.append((entry, first))
    return result


def comparison_groups(pool: set[int], first: set[int], failures: set[int],
                      terms: dict, rise: set[int]) -> dict:
    """Apply pbar exclusion and exclude all current failures from the controls."""
    failed = {cell for cell in pool & first if terms[cell]["pbar"] > 0}
    controls = pool - failures
    return {"all": (failed, controls), "rise": (failed & rise, controls & rise)}


def finite_median(values: list[float]) -> float | None:
    """Aggregate within a parent without converting missing evidence to zeros."""
    usable = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    return float(np.median(usable)) if len(usable) else None


def sign_test(values: list[float], reference: float = .5) -> dict:
    """Exact two-sided parent/case sign test; ties are explicitly excluded."""
    usable = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    below, above = int(np.sum(usable < reference)), int(np.sum(usable > reference))
    ties, n = int(np.sum(usable == reference)), below + above
    differences = usable - reference
    wp = None
    if np.any(differences != 0) and len(differences) >= 2:
        wp = float(wilcoxon(differences, zero_method="wilcox").pvalue)
    return {"n_total": len(usable), "n": n, "below": below, "above": above, "ties": ties,
            "direction": "lower" if below > above else "higher" if above > below else "balanced",
            "p": float(binomtest(below, n, .5).pvalue) if n else None, "wilcoxon_p": wp}


def holm(values: list[float | None]) -> list[float | None]:
    """Holm-adjust a prespecified family, excluding unavailable tests."""
    valid = [(i, float(p)) for i, p in enumerate(values) if p is not None and np.isfinite(p)]
    ordered = sorted(valid, key=lambda pair: pair[1])
    result: list[float | None] = [None] * len(values)
    maximum = 0.
    for rank, (i, p) in enumerate(ordered):
        maximum = max(maximum, min(1., (len(ordered) - rank) * p))
        result[i] = maximum
    return result


def utc_now() -> str:
    """Return the timestamp used in execution and provenance records."""
    return datetime.now(timezone.utc).isoformat()


def configure_logging() -> None:
    """Use readable timestamps and the explicit UTF-8 command-line mode."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def reserve(directory: Path) -> None:
    """Refuse to replace results belonging to an earlier completed stage."""
    directory.mkdir(parents=True, exist_ok=False)


def write_table_manifest(directory: Path) -> None:
    """List generated CSV/parquet row counts, fields and source distributions."""
    records = []
    for path in sorted(directory.glob("*")):
        if path.suffix not in {".csv", ".parquet"} or path.name == "table_manifest.csv":
            continue
        try:
            frame = (pd.read_parquet(path) if path.suffix == ".parquet"
                     else pd.read_csv(path, encoding="utf-8-sig"))
        except pd.errors.EmptyDataError:
            records.append({"file": path.name, "rows": 0, "columns": "[]", "source_types": "{}"})
            continue
        records.append({"file": path.name, "rows": len(frame), "columns": json.dumps(frame.columns.tolist()),
                        "source_types": json.dumps(frame.source_type.value_counts().to_dict())
                        if "source_type" in frame else "see companion provenance"})
    write_csv(directory / "table_manifest.csv", records)

