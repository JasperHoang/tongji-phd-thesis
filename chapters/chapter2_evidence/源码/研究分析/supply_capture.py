"""Passive capture of the original supply-check systems during a gate run (research plan 1.2).

While Controller.run executes, the class attribute `PressureSupply.record` of the
campaign module `coal_pressure_supply` (loaded by code/ssd_v15/repairs.py) is wrapped.
The original `PressureSupply.solve` calls `self.record(row)` for every supply iteration it
logs (new negative pressures, infeasible storage, accepted limited rows, active-set
cycles). The wrapper reads that call's actual locals: the last assembled flow matrix F,
the returned w and p, the leakoff arrays and the continuity demand, and copies them to
<directory>/supply_<k>.npz with one line per row in index.jsonl.

Nothing is assembled, solved or edited. Any error inside the capture, including a failed
index write, is counted and swallowed, so the original record call and the run continue
unchanged. A source array whose digest changes during the copy also counts as an error.
Batch A entries do not rebind `record` on the instance (checked: they wrap only
`PressureSupply.solve`), so the class attribute is the one called.
"""
from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
import sys
import time

# numpy is imported inside functions: the gate's preflight requires that the entry,
# not the gate, imports numpy first in the replay process.
SUPPLY_MODULE = "coal_pressure_supply"
LOCALS = ("self", "system_args", "F", "w", "p", "L", "potential", "Q", "demand", "required", "local",
          "arithmetic", "dt", "limited")


def digest(array) -> str:
    import numpy as np
    array = np.asarray(array)
    return hashlib.sha256(repr((array.shape, array.dtype.str)).encode() + array.tobytes()).hexdigest()


def plain(value):
    import numpy as np
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def matrix_parts(F) -> dict:
    """CSR parts of a sparse or dense matrix, as new arrays (F itself is not converted in place)."""
    import numpy as np
    if hasattr(F, "tocsr"):
        csr = F.tocsr(copy=True)
        return {"F_data": csr.data.copy(), "F_indices": csr.indices.copy(), "F_indptr": csr.indptr.copy(),
                "F_shape": np.asarray(csr.shape)}
    return {"F_dense": np.array(F, copy=True)}


class SupplyCapture:
    """Wrap PressureSupply.record for one Controller.run; copy actual locals per row."""

    def __init__(self, directory: Path, limit: int = 200, module_name: str = SUPPLY_MODULE):
        if limit < 0:
            raise ValueError("limit must be non-negative")
        self.directory, self.limit, self.module_name = Path(directory), limit, module_name
        self.owner = self.original = self.installed = None
        self.rows = self.saved = self.errors = 0

    def attach(self) -> None:
        module = sys.modules.get(self.module_name)
        if module is None or not hasattr(module, "PressureSupply"):
            raise RuntimeError(f"Supply capture: module {self.module_name} with PressureSupply is not loaded")
        self.directory.mkdir(parents=True, exist_ok=False)
        self.owner, self.original = module.PressureSupply, module.PressureSupply.record
        capture, original = self, self.original

        def record(supply, row):
            frame = inspect.currentframe().f_back
            try:
                capture.capture(row, frame.f_locals)
            except Exception:  # noqa: BLE001 - the capture must never alter the solver's control flow
                capture.errors += 1
            finally:
                del frame
            return original(supply, row)

        record.__wrapped__ = original
        self.installed = record
        self.owner.record = record

    def detach(self) -> None:
        if self.owner is None:
            return
        if self.owner.__dict__.get("record") is not self.installed:
            raise RuntimeError("Another hook replaced PressureSupply.record during the run")
        self.owner.record = self.original
        self.append({"summary": True, "rows": self.rows, "saved": self.saved, "errors": self.errors})

    def safe_append(self, entry: dict) -> None:
        try:
            self.append(entry)
        except Exception:  # noqa: BLE001 - disk errors are counted, never raised into the solver
            self.errors += 1

    def append(self, entry: dict) -> None:
        with (self.directory / "index.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(plain(entry), allow_nan=True) + "\n")

    def capture(self, row, local: dict) -> None:
        import numpy as np
        self.rows += 1
        entry = {"sequence": self.rows, "row": dict(row) if isinstance(row, dict) else row}
        try:
            missing = [name for name in LOCALS if name not in local]
            if missing:
                raise KeyError(f"missing supply locals: {missing}")
            if self.saved >= self.limit:
                entry["saved"] = False
                return
            started = time.perf_counter()
            args = local["system_args"]
            ids = np.asarray(args[0], dtype=int)
            old, mat = args[5], args[7]
            sources = {"w": local["w"], "p": local["p"], "L": local["L"], "potential": local["potential"],
                       "Q": local["Q"], "demand": local["demand"], "required": local["required"],
                       "local": local["local"], "old_w": old.w, "old_p": old.pFluid}
            before = {name: digest(value) for name, value in sources.items()}
            payload = {
                "ids": ids.copy(), "free": np.array(args[1], dtype=int), "tips": np.array(args[2], dtype=int),
                "imposed": np.array(args[3], dtype=float), "bound": np.array(args[4], dtype=float),
                "active": np.array(args[15], dtype=int),
                # pressure_supply.solve assembles with self.context['limited']; its local `limited`
                # already holds the next iteration's set (after release).
                "limited_assembled": np.array(local["self"].context["limited"], dtype=int),
                "limited_next": np.array(local["limited"], dtype=int),
                "w": np.asarray(local["w"])[ids].copy(), "p": np.asarray(local["p"])[ids].copy(),
                "L": np.asarray(local["L"])[ids].copy(), "potential": np.asarray(local["potential"])[ids].copy(),
                "Q": np.asarray(local["Q"])[ids].copy(), "old_w": np.asarray(old.w)[ids].copy(),
                "old_p": np.asarray(old.pFluid)[ids].copy(), "sigma": np.asarray(mat.SigmaO)[ids].copy(),
                "demand": np.array(local["demand"], copy=True), "required": np.array(local["required"], copy=True),
                "local": np.array(local["local"], copy=True), "dt": np.asarray(float(local["dt"])),
                "arithmetic": np.asarray(float(local["arithmetic"])), "old_time": np.asarray(float(old.time)),
                "area": np.asarray(float(old.mesh.EltArea)),
                "old_EltTip": np.array(old.EltTip, dtype=int), "old_FillF": np.array(old.FillF, dtype=float),
                "old_l": np.array(old.l, dtype=float), "old_v": np.array(old.v, dtype=float),
                "old_EltRibbon": np.array(old.EltRibbon, dtype=int),
                "old_sgndDist": np.asarray(old.sgndDist)[ids].copy(),
                **matrix_parts(local["F"]),
            }
            self.saved += 1
            path = self.directory / f"supply_{self.saved:05d}.npz"
            np.savez_compressed(path, **payload)
            unchanged = before == {name: digest(value) for name, value in sources.items()}
            if not unchanged:
                self.errors += 1
            entry.update(saved=True, file=path.name, unchanged=unchanged, wall_s=time.perf_counter() - started)
        except Exception as error:  # noqa: BLE001 - a capture failure must never alter the run
            self.errors += 1
            entry["error"] = f"{type(error).__name__}: {error}"
        finally:
            self.safe_append(entry)
