"""H1-2: reproduce the frozen analysis and evaluate prespecified subsets.

This driver only reads campaign evidence. Original CSV bytes are preserved in the
regression copy. New provenance and exact-p summaries are written separately.
The original interface_tests_v2 module is never edited.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import interface_tests_v2 as interface
import pandas as pd
from scipy.stats import binomtest

R = SCRIPTS.parent
CAMPAIGN = R.parent / "16_煤层PL3D_150m_3m_180s_20261027"
LAYERS = CAMPAIGN / "inputs/regional_context_layers_150m.csv"
OUT = R / "handoff_H1H2/h1_2"
ABANDONED = frozenset({1977, 2013, 2025, 2031, 2046, 2073})
V17 = "40abfcba1ae6"
MAIN = "dist|any|table|kc"
SECONDARY = "dist|first_any|table|kc"
REPORTED = (MAIN, SECONDARY, "dist|any|table|k1", "dist|first_any|table|k1")


def write_json(path: Path, value: dict) -> None:
    """Write a derived report within a newly reserved task directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"source_type": "derived", **value}, ensure_ascii=False, indent=2),
                    encoding="utf-8")


def select_subset(events: pd.DataFrame, files: pd.DataFrame, strict: bool,
                  noab: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filter both tables without changing rows or case weights."""
    chosen = files.copy()
    if strict:
        chosen = chosen[chosen.kernel_fingerprint == V17]
    if noab:
        chosen = chosen[~chosen.case_depth_m.isin(ABANDONED)]
    selected = events[events.file_id.isin(chosen.file_id)].copy()
    if noab:
        selected = selected[~selected.case_depth_m.isin(ABANDONED)].copy()
    return selected, chosen.copy()


def save_events(directory: Path, events: pd.DataFrame, files: pd.DataFrame) -> None:
    """Reserve a new directory; refuse to replace an earlier analysis input."""
    directory.mkdir(parents=True, exist_ok=False)
    events.to_parquet(directory / "events.parquet", index=False)
    files.to_csv(directory / "log_files.csv", index=False, encoding="utf-8-sig")
    write_json(directory / "provenance.json", {
        "events_source_type": "campaign_log", "event_rows": len(events), "files": len(files),
        "note": "Regression-compatible event columns retained; source provenance is in this companion."})


def run_test(events: Path, output: Path, timeout: int = 3600,
             window: float | None = None) -> dict:
    """Run the unchanged analysis once with a cap and an auditable command."""
    output.mkdir(parents=True, exist_ok=False)
    if window is None:
        command = [sys.executable, "-I", "-B", "-X", "utf8",
                   str(SCRIPTS / "interface_tests_v2.py")]
    else:
        command = [sys.executable, "-I", "-B", "-X", "utf8", str(Path(__file__)),
                   "--stage", "window-child", "--window", repr(window)]
    command += ["--events-dir", str(events), "--layers", str(LAYERS), "--out-dir", str(output)]
    report = {"command": command, "started_utc": datetime.now(timezone.utc).isoformat(),
              "timeout_s": timeout, "status": "running"}
    write_json(output / "execution.json", report)
    env = {**os.environ, **{key: "1" for key in
           ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")}}
    started = time.monotonic()
    try:
        with (output / "run.log").open("w", encoding="utf-8") as stream:
            completed = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                       env=env, timeout=timeout, check=False)
        report.update(status="finished", return_code=completed.returncode)
    except subprocess.TimeoutExpired:
        report.update(status="timeout", return_code=None)
        raise
    finally:
        report["wall_s"] = time.monotonic() - started
        write_json(output / "execution.json", report)
    if report["return_code"] != 0:
        raise RuntimeError(f"Analysis failed; inspect {output / 'run.log'}")
    result = json.loads((output / "results_v2.json").read_text(encoding="utf-8"))
    logging.getLogger(__name__).info("%s finished: %.1f s, %s", output.name, report["wall_s"], result["counts"])
    return result


def exact_summary(label: str, result: dict) -> list[dict]:
    """Recalculate unrounded binomial p values from the stored sign counts."""
    rows = []
    for metric in REPORTED:
        item = result["results"][metric]
        effect, against = item.get("case_sign_effect_vs_against", [0, 0])
        n = effect + against
        p = float(binomtest(effect, n, 0.5).pvalue) if n else None
        rows.append({"subset": label, "test": metric, "n_cases": item["n_cases"],
                     "direction": item.get("direction"), "effect": effect, "against": against,
                     "ties": item.get("case_sign_ties", 0), "sign_p_two_sided": p,
                     "wilcoxon_p_two_sided": item.get("case_wilcoxon_p_two_sided"),
                     "supported": item.get("direction") == "closer" and p is not None and p < .05,
                     "source_type": "derived"})
    return rows


def require_regression() -> None:
    """Require the frozen whole-table regression before any variant."""
    report = OUT / "regression_report.json"
    if not report.exists() or not json.loads(report.read_text(encoding="utf-8"))["identical"]:
        raise RuntimeError("H1-2 whole-table byte regression has not passed.")


def regression() -> None:
    """Copy the two input tables, execute the original CLI and compare bytes."""
    events = OUT / "events_all"
    events.mkdir(parents=True, exist_ok=False)
    for name in ("events.parquet", "log_files.csv"):
        shutil.copyfile(R / "events" / name, events / name)
    result = run_test(events, OUT / "out_all")
    original = R / "outputs/interface_test_events/tests_v2.csv"
    current = OUT / "out_all/tests_v2.csv"
    identical = original.read_bytes() == current.read_bytes()
    report = {"identical": identical, "original": str(original), "current": str(current),
              "sha_original": hashlib.sha256(original.read_bytes()).hexdigest(),
              "sha_current": hashlib.sha256(current.read_bytes()).hexdigest(),
              "counts": result["counts"]}
    write_json(OUT / "regression_report.json", report)
    if not identical:
        raise RuntimeError("Frozen tests_v2.csv byte regression failed; review before continuing.")


def subsets() -> None:
    """Evaluate S1/S2/S3 using the exact, prespecified table filters."""
    require_regression()
    events = pd.read_parquet(OUT / "events_all/events.parquet")
    files = pd.read_csv(OUT / "events_all/log_files.csv", encoding="utf-8-sig")
    definitions = [("S1", "v17", True, False), ("S2", "noab", False, True),
                   ("S3", "v17_noab", True, True)]
    for _, tag, strict, noab in definitions:
        selected, chosen = select_subset(events, files, strict, noab)
        save_events(OUT / f"events_{tag}", selected, chosen)
    # Independent read-only analyses; no solver processes are involved here.
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {label: executor.submit(run_test, OUT / f"events_{tag}", OUT / f"out_{tag}")
                   for label, tag, _, _ in definitions}
        results = {label: future.result() for label, future in futures.items()}
    original = json.loads((OUT / "out_all/results_v2.json").read_text(encoding="utf-8"))
    rows = exact_summary("S0", original)
    for label, result in results.items():
        rows.extend(exact_summary(label, result))
    pd.DataFrame(rows).to_csv(OUT / "subsets_summary.csv", index=False, encoding="utf-8-sig")


def windows() -> None:
    """Run the two prespecified exploratory side-window sensitivities."""
    require_regression()
    rows = []
    for window in (.5, 1.5):
        tag = str(window).replace(".", "p")
        result = run_test(OUT / "events_all", OUT / f"out_window_{tag}", window=window)
        for event in ("any", "infeasible"):
            for side in interface.SIDE_CLASSES:
                item = result["results"][f"side|{event}"][side]
                effect, against = item.get("case_sign_effect_vs_against", [0, 0])
                n = effect + against
                rows.append({"window_m": window, "event": event, "side": side,
                             "analysis": "exploratory", "effect": effect, "against": against,
                             "ties": item.get("case_sign_ties", 0),
                             "p": float(binomtest(effect, n).pvalue) if n else None,
                             "source_type": "derived", **{key: item.get(key) for key in
                                 ("n_cases", "direction", "T_obs", "T_null_mean")}})
    pd.DataFrame(rows).to_csv(OUT / "side_window.csv", index=False, encoding="utf-8-sig")


def main() -> None:
    """Dispatch only explicit stages; completed outputs are never overwritten."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True,
                        choices=["regression", "subsets", "windows", "window-child"])
    parser.add_argument("--window", type=float)
    parser.add_argument("--events-dir", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--layers", type=Path)
    args = parser.parse_args()
    if args.stage == "window-child":
        if args.window not in (.5, 1.5):
            raise ValueError("Only the two prespecified window values are allowed.")
        interface.WINDOW_M = args.window
        sys.argv = [str(SCRIPTS / "interface_tests_v2.py"), "--events-dir", str(args.events_dir),
                    "--layers", str(args.layers), "--out-dir", str(args.out_dir)]
        interface.main()
    else:
        {"regression": regression, "subsets": subsets, "windows": windows}[args.stage]()


if __name__ == "__main__":
    main()

