"""Fetch the pinned public PyFrac source into this project's vendor directory."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile

COMMIT = "1d405d09cf41c59bb652df7f35ec2f5d276bc9c5"
URL = f"https://codeload.github.com/GeoEnergyLab-EPFL/PyFrac/zip/{COMMIT}"
ARCHIVE_SHA256 = "268e2b52202693666a8b79509f183a877c3ba37fbb34ff64e7bce052127dc64e"


def main() -> None:
    vendor = Path(__file__).resolve().parent / "vendor"
    vendor.mkdir(parents=True, exist_ok=True)
    archive_path = vendor / f"PyFrac-{COMMIT}.zip"
    if not archive_path.exists():
        request = urllib.request.Request(URL, headers={"User-Agent": "single-fracture-example"})
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()
        temporary = archive_path.with_suffix(".part")
        temporary.write_bytes(data)
        temporary.replace(archive_path)
    destination = (vendor / f"PyFrac-{COMMIT}").resolve()
    archive_hash = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    if archive_hash != ARCHIVE_SHA256:
        raise ValueError("PyFrac archive does not match the pinned SHA-256.")
    with zipfile.ZipFile(archive_path) as archive:
        for entry in archive.infolist():
            target = (vendor / entry.filename).resolve()
            if not target.is_relative_to(destination):
                raise ValueError(f"Unsafe archive path: {entry.filename}")
            if (entry.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"Archive symlink: {entry.filename}")
        archive.extractall(vendor)
    metadata = {
        "repository": "https://github.com/GeoEnergyLab-EPFL/PyFrac",
        "commit": COMMIT,
        "archive_url": URL,
        "archive_sha256": archive_hash,
        "source_directory": destination.name,
    }
    (vendor / "provenance.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
