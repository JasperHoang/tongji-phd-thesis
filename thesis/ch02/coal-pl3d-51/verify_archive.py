"""Validate the chapter 2 coal PL3D archive without rerunning the solver."""

import argparse
import csv
import hashlib
import math
import zipfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def csv_rows(relative):
    with (ROOT / relative).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def verify_digest(handle, expected, label):
    if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {label}")


def verify_file(path, size, expected):
    if path.stat().st_size != int(size):
        raise ValueError(f"Size mismatch: {path}")
    with path.open("rb") as handle:
        verify_digest(handle, expected, path)


def verify_files(attachments):
    manifest = csv_rows("manifest.csv")
    if len({row["package_path"] for row in manifest}) != len(manifest):
        raise ValueError("The manifest contains duplicate paths")
    with ExitStack() as stack:
        archives = {}
        if attachments is not None:
            for row in csv_rows("attachments.csv"):
                path = attachments / row["filename"]
                verify_file(path, row["bytes"], row["sha256"])
                if path.suffix == ".zip":
                    archives[path.name] = stack.enter_context(zipfile.ZipFile(path))
        counts = Counter()
        for row in manifest:
            location = row["location"]
            relative = row["package_path"]
            if location == "Git":
                verify_file(ROOT / relative, row["bytes"], row["sha256"])
            elif attachments is None:
                continue
            elif location.endswith(".pptx"):
                verify_file(attachments / location, row["bytes"], row["sha256"])
            else:
                archive = archives[location]
                if archive.getinfo(relative).file_size != int(row["bytes"]):
                    raise ValueError(f"Size mismatch inside {location}: {relative}")
                with archive.open(relative) as handle:
                    verify_digest(handle, row["sha256"], relative)
            counts[location] += 1
        for location, archive in archives.items():
            if len(archive.namelist()) != counts[location]:
                raise ValueError(f"Unexpected number of members in {location}")
        return sum(counts.values())


def verify_terminals():
    rows = csv_rows("data/terminal-index.csv")
    if [int(row["depth_m"]) for row in rows] != list(range(1950, 2101, 3)):
        raise ValueError("Expected exactly 51 ordered depths at 3 m spacing")
    for row in rows:
        if row["native_endpoint"] != "True" or not math.isclose(
            float(row["added_volume_m3"]), 3.6, rel_tol=0, abs_tol=1e-9,
        ):
            raise ValueError(f"Invalid terminal state at {row['depth_m']} m")
        with np.load(ROOT / row["field"], allow_pickle=False) as field:
            dx, dz = float(field["hx_m"]), float(field["hy_m"])
            fill = field["fill_fraction"].reshape(int(field["ny"]), int(field["nx"]))
            opening = field["aperture_m"]
            metrics = {
                "L_m": fill.sum(axis=1).max() * dx,
                "H_m": fill.sum(axis=0).max() * dz,
                "W_mm": opening.max() * 1000,
                "area_m2": fill.sum() * dx * dz,
                "volume_m3": opening.sum() * dx * dz,
            }
        for key, actual in metrics.items():
            if not math.isclose(actual, float(row[key]), rel_tol=0, abs_tol=1e-8):
                raise ValueError(f"Metric mismatch at {row['depth_m']} m: {key}")
    return len(rows)


def verify_steps():
    accepted = csv_rows("process/accepted-state-index.csv")
    entries = {row["package_path"]: row for row in csv_rows("manifest.csv")}
    published = csv_rows("PL3D_51_20261214/核验记录/step_checks.csv")
    reproduced = [row for row in accepted if row["phase"] == "2026-12-14"]
    if len(published) != 177 or Counter(row["sha256"] for row in published) != Counter(
        row["sha256"] for row in reproduced
    ):
        raise ValueError("The December 14 step inventory does not match the signed table")
    for row in accepted:
        state = entries[row["state_path"]]
        schema = entries[row["schema_path"]]
        receipt = entries[row["receipt"]]
        if state["sha256"] != row["sha256"] or state["location"] != row["attachment"]:
            raise ValueError(f"Invalid step manifest entry: {row['state_path']}")
        if schema["location"] != state["location"] or receipt["location"] != "Git":
            raise ValueError(f"Invalid companion entry: {row['state_path']}")
    return len(accepted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attachments", type=Path, help="Directory containing all four release assets")
    args = parser.parse_args()
    print(f"Verified files: {verify_files(args.attachments)}")
    print(f"Verified terminal metrics: {verify_terminals()}")
    print(f"Verified accepted-state index: {verify_steps()}")


if __name__ == "__main__":
    main()
