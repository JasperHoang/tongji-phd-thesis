"""Load the pinned, unmodified PyFrac checkout without a global installation."""
from __future__ import annotations

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
COMMIT = "1d405d09cf41c59bb652df7f35ec2f5d276bc9c5"
SOURCE = ROOT / "vendor" / f"PyFrac-{COMMIT}"


def load_solver() -> None:
    if not (SOURCE / "pyfrac" / "controller.py").is_file():
        raise FileNotFoundError("Pinned PyFrac is missing; run single_fracture/fetch_pyfrac.py first.")
    os.environ.setdefault("MPLBACKEND", "Agg")
    sys.path.insert(0, str(SOURCE))
