"""Passive wet-geometry capture and strict reconstruction of saved WetFlux systems.

No numpy, scipy, campaign or solver module is imported before the original entry.
The import observer only replaces wet_flux.matrix with a transparent wrapper.
SupplyCapture remains responsible for the original supply data and first-level
logging. Only newly created capture files are augmented by this subclass.
"""
from __future__ import annotations

import functools
import inspect
import sys
from pathlib import Path

sys.dont_write_bytecode = True
from batch_a_gate import AfterImport
from supply_capture import SUPPLY_MODULE, SupplyCapture

WET_FIELDS = ("wet_ids", "wet_fraction", "wet_faces", "wet_in_crack", "wet_call_count")


def copy_geometry(arguments: dict, count: int) -> dict:
    """Copy the actual matrix arguments without retaining mutable input views."""
    import numpy as np
    ids = np.asarray(arguments["ids"], dtype=int)
    neighbors = np.asarray(arguments["neighbors"])[ids]
    return {
        "wet_ids": ids.copy(),
        "wet_fraction": np.asarray(arguments["fraction"])[ids].copy(),
        "wet_faces": np.asarray(arguments["wet_faces"])[ids].copy(),
        "wet_in_crack": np.asarray(arguments["in_crack"])[neighbors].copy(),
        "wet_neighbors": neighbors.copy(),
        "wet_local_neighbors": np.array(arguments["local_neighbors"], copy=True),
        "wet_mu": np.asarray(float(arguments["mu"])),
        "wet_dx": np.asarray(float(arguments["dx"])),
        "wet_dy": np.asarray(float(arguments["dy"])),
        "wet_call_count": np.asarray(count),
        # Diagnostic only. Strict validation below must use the supply's returned w.
        "wet_assembly_w": np.asarray(arguments["w"])[ids].copy(),
    }


class WetSupplyCapture(SupplyCapture):
    """Capture supply rows and the last actual wet matrix's copied geometry."""

    wet_enabled = True

    def __init__(self, directory: Path, limit: int = 200,
                 module_name: str = SUPPLY_MODULE) -> None:
        """Initialize standard-library-only bookkeeping before the entry loads."""
        super().__init__(directory, limit, module_name)
        self.finder = None
        self.wet_module = self.wet_original = self.wet_installed = None
        self.latest: dict | None = None
        self.wet_calls = 0

    def start(self) -> None:
        """Observe the original import without importing WetFlux ourselves."""
        # Resolve the standard-library observer before run_entry deliberately
        # removes the research scripts directory from the entry's sys.path.
        if self.finder is not None:
            raise RuntimeError("Wet import observer already installed")
        if "wet_flux" in sys.modules:
            raise RuntimeError("wet_flux was imported before the original entry")
        self.finder = AfterImport("wet_flux", self.bind_wet_module)
        sys.meta_path.insert(0, self.finder)

    def bind_wet_module(self, module: object) -> None:
        """Install a transparent matrix wrapper immediately after module import."""
        if self.wet_module is not None:
            raise RuntimeError("Wet matrix already wrapped")
        original = module.matrix
        signature = inspect.signature(original)
        owner = self

        @functools.wraps(original)
        def observed(*args, **kwargs):
            # The original call owns both its numerical behavior and exceptions.
            result = original(*args, **kwargs)
            owner.wet_calls += 1
            try:
                bound = signature.bind(*args, **kwargs)
                bound.apply_defaults()
                owner.latest = copy_geometry(bound.arguments, owner.wet_calls)
            except (KeyError, TypeError, ValueError, IndexError, MemoryError):
                owner.errors += 1
                owner.latest = None
            return result

        self.wet_module, self.wet_original = module, original
        self.wet_installed = observed
        module.matrix = observed

    def attach(self) -> None:
        """Attach the original supply hook only after the wet import was observed."""
        if self.wet_module is None:
            raise RuntimeError("Original entry did not import wet_flux")
        super().attach()

    def append(self, entry: dict) -> None:
        """Augment this run's new NPZ before its index row is finally written."""
        if entry.get("saved") and entry.get("file"):
            import numpy as np
            try:
                if self.latest is None:
                    raise RuntimeError("No actual wet matrix call preceded this supply row")
                path = self.directory / entry["file"]
                with np.load(path, allow_pickle=False) as saved:
                    payload = {key: np.array(saved[key], copy=True) for key in saved.files}
                payload.update({key: value.copy() for key, value in self.latest.items()})
                np.savez_compressed(path, **payload)
                entry["wet_saved"] = True
                entry["wet_call_count"] = self.wet_calls
            except (OSError, RuntimeError, ValueError, KeyError, MemoryError) as error:
                self.errors += 1
                entry["wet_saved"] = False
                entry["wet_capture_error"] = f"{type(error).__name__}: {error}"
        super().append(entry)

    def stop(self) -> None:
        """Remove the observer and restore only the matrix hook owned by us."""
        if self.finder is not None and self.finder in sys.meta_path:
            sys.meta_path.remove(self.finder)
        self.finder = None
        if self.wet_module is None:
            return
        if self.wet_module.matrix is not self.wet_installed:
            raise RuntimeError("Another hook replaced wet_flux.matrix during capture")
        self.wet_module.matrix = self.wet_original
        self.wet_module = None


def reconstruct_coefficients(z) -> tuple:
    """Reconstruct the four actual wet face coefficients using captured supply w.

    Uses the exact operation order of wet_flux.matrix. Missing active neighbors
    or different ids invalidate reconstruction instead of substituting values.
    """
    import numpy as np
    ids = z["ids"].astype(int)
    if not np.array_equal(ids, z["wet_ids"].astype(int)):
        raise ValueError("wet_ids differs from supply ids")
    n = len(ids)
    fraction = z["wet_fraction"]
    faces, inside = z["wet_faces"], z["wet_in_crack"]
    if fraction.shape != (n,) or faces.shape != (n, 4) or inside.shape != (n, 4):
        raise ValueError("Invalid wet geometry shapes")
    local = z["wet_local_neighbors"].astype(int)
    if local.shape != (n, 4) or np.any(local < 0) or np.any(local > n):
        raise ValueError("Invalid wet local neighbor indices")
    wet_width = np.divide(z["w"], fraction, out=np.zeros_like(z["w"]), where=fraction > 0.)
    extended = np.r_[wet_width, 0.]
    if np.any((local == n) & (inside != 0)):
        raise ValueError("Active wet neighbor absent from captured system")
    edge = (wet_width[:, None] + extended[local]) / 2
    edge = edge * inside
    coeff = edge**3 * faces / float(z["wet_mu"])
    coeff[:, :2] /= float(z["wet_dx"])**2
    coeff[:, 2:] /= float(z["wet_dy"])**2
    return coeff, local, wet_width


def validate_wet_matrix(z, tolerance: float = 1e-12) -> dict:
    """Compare every nonzero and the sparsity pattern against the saved F."""
    import numpy as np
    from scipy import sparse
    try:
        coeff, local, _ = reconstruct_coefficients(z)
        n = len(z["ids"])
        diagonal = -(coeff[:, 0] + coeff[:, 1] + coeff[:, 2] + coeff[:, 3])
        row = np.r_[np.arange(n), np.repeat(np.arange(n), 4)]
        col = np.r_[np.arange(n), local.ravel()]
        rebuilt = sparse.coo_matrix((np.r_[diagonal, coeff.ravel()], (row, col)),
                                    shape=(n, n + 1)).tocsr()
        original = sparse.csr_matrix((z["F_data"], z["F_indices"], z["F_indptr"]),
                                     shape=tuple(z["F_shape"]))
        rebuilt.eliminate_zeros()
        original.eliminate_zeros()
        rebuilt.sort_indices()
        original.sort_indices()
        same_pattern = (rebuilt.shape == original.shape and
                        np.array_equal(rebuilt.indptr, original.indptr) and
                        np.array_equal(rebuilt.indices, original.indices))
        relative = (float(np.max(np.abs(rebuilt.data - original.data) / np.abs(original.data)))
                    if same_pattern and len(original.data) else 0. if same_pattern else None)
        passed = same_pattern and relative is not None and np.isfinite(relative) and relative <= tolerance
        return {"source_type": "derived", "valid": bool(passed), "same_pattern": same_pattern,
                "max_relative_error": relative, "tolerance": tolerance}
    except (ValueError, KeyError, IndexError, TypeError) as error:
        return {"source_type": "derived", "valid": False, "error": str(error), "tolerance": tolerance}


def wet_decomposition(z, terms: dict) -> dict:
    """Add the three log K terms only to a strictly validated wet system."""
    import numpy as np
    validation = validate_wet_matrix(z)
    if not validation["valid"]:
        raise ValueError(f"Wet reconstruction failed: {validation}")
    coeff, local, wet_width = reconstruct_coefficients(z)
    direction_c = np.array([1 / float(z["wet_dx"])**2] * 2 +
                           [1 / float(z["wet_dy"])**2] * 2) / float(z["wet_mu"])
    for row, cell in enumerate(z["ids"].astype(int)):
        if cell not in terms or wet_width[row] <= 0:
            continue
        eligible = (coeff[row] > 0) & (local[row] != row) & (local[row] < len(wet_width))
        face_sum = float(np.sum(direction_c[eligible] * z["wet_faces"][row, eligible]))
        if face_sum <= 0:
            continue
        bound = terms[cell]["K"] / (face_sum * (wet_width[row] / 2)**3)
        terms[cell].update(Kwet_bound=bound, wet_width_m=float(wet_width[row]),
                           wet_face_sum=face_sum, log_wet_face=float(np.log(face_sum)),
                           log_wet_width=float(3 * np.log(wet_width[row] / 2)),
                           log_wet_neighbor=float(np.log(bound)))
    return terms

