"""layer_config.py — load layers.json and assign per-cell / per-face geomech params.

This module is the single source of truth for the 3-layer geological model.
Downstream modules (elasticity_fem, biot_coupling, tpfa, geostatic) accept
optional per-cell / per-face arrays produced here and fall back to scalar
defaults if they are not supplied.

Conventions
-----------
- Tension positive. sigma_h/H/V in layers.json are POSITIVE magnitudes [MPa];
  on the boundary they enter as compressive tractions (negative components).
- Layers in layers.json are ordered top → bottom (z_top descending).
  layer_id 0 = topmost layer; n_layers - 1 = bottom.
- Boundary inclusion: a cell at exactly z = layer boundary (e.g. z = -20)
  is assigned to the FIRST matched layer when iterating top-down (i.e. the
  upper layer of the two it touches). Cell centers from tetgen never land
  exactly on a layer boundary in practice.

Public API
----------
LayerConfig.from_json(path)            load and validate
LayerConfig.layer_id_of_z(z)           (n,) → (n,) per-z layer index
LayerConfig.per_cell(prop, z)          (n,) → (n,) per-cell property array
LayerConfig.E_Pa / nu / alpha / ...    (n_layers,) per-layer arrays
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# Container
# ---------------------------------------------------------------------------

@dataclass
class LayerConfig:
    """Parsed layers.json. All stress/elasticity values converted to SI (Pa)."""

    domain: dict
    layers: list[dict]
    global_params: dict
    bc: dict
    mesh_path: str
    source_path: Path | None = None

    # cached numpy arrays (populated in __post_init__)
    _z_tops: np.ndarray = field(init=False, repr=False)
    _z_bots: np.ndarray = field(init=False, repr=False)
    _E_Pa: np.ndarray = field(init=False, repr=False)
    _nu: np.ndarray = field(init=False, repr=False)
    _alpha: np.ndarray = field(init=False, repr=False)
    _phi: np.ndarray = field(init=False, repr=False)
    _k_m: np.ndarray = field(init=False, repr=False)
    _c_s: np.ndarray = field(init=False, repr=False)
    _sigma_h_Pa: np.ndarray = field(init=False, repr=False)
    _sigma_H_Pa: np.ndarray = field(init=False, repr=False)
    _sigma_V_Pa: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        L = self.layers
        n = len(L)
        if n == 0:
            raise ValueError("At least one layer is required")
        self._z_tops = np.array([l["z_top"] for l in L], dtype=np.float64)
        self._z_bots = np.array([l["z_bot"] for l in L], dtype=np.float64)
        if (not np.isfinite(np.r_[self._z_tops, self._z_bots]).all()
                or (self._z_tops <= self._z_bots).any()):
            raise ValueError("Each layer needs finite z_top > z_bot")
        if not np.all(np.diff(self._z_tops) < 0):
            raise ValueError(
                f"layers must be ordered top→bottom (z_top descending), got "
                f"z_tops={self._z_tops.tolist()}"
            )
        # contiguity
        for i in range(n - 1):
            if not np.isclose(self._z_bots[i], self._z_tops[i + 1]):
                raise ValueError(
                    f"layers {i} and {i+1} not contiguous: "
                    f"z_bot[{i}]={self._z_bots[i]} vs z_top[{i+1}]={self._z_tops[i+1]}"
                )

        self._E_Pa = np.array([l["elasticity"]["E_GPa"] * 1e9 for l in L])
        self._nu = np.array([l["elasticity"]["nu"] for l in L])
        self._alpha = np.array([l["biot"]["alpha"] for l in L])
        self._phi = np.array([l["flow"]["phi"] for l in L])
        self._k_m = np.array([l["flow"]["k_m_m2"] for l in L])
        self._c_s = np.array(
            [l["flow"].get("c_s_1_per_Pa", 1.0e-11) for l in L]
        )
        self._sigma_h_Pa = np.array([l["stress"]["sigma_h_MPa"] * 1e6 for l in L])
        self._sigma_H_Pa = np.array([l["stress"]["sigma_H_MPa"] * 1e6 for l in L])
        self._sigma_V_Pa = np.array([l["stress"]["sigma_V_MPa"] * 1e6 for l in L])

    # ---- I/O ----------------------------------------------------------------

    @classmethod
    def from_json(cls, path: Path | str) -> "LayerConfig":
        path = Path(path).resolve()
        cfg = json.loads(path.read_text(encoding="utf-8-sig"))
        return cls(
            domain=cfg["domain"],
            layers=cfg["layers"],
            global_params=cfg["global"],
            bc=cfg["bc"],
            mesh_path=cfg["mesh_path"],
            source_path=path,
        )

    def resolve_mesh_path(self) -> Path:
        """Resolve mesh_path to an absolute Path.

        Convention: mesh_path in layers.json is relative to the PROJECT ROOT
        (the directory containing config/layers.json), not to the JSON file
        itself. V6 defaults to 'data/mesh_v6.npz' within the package.
        """
        if self.source_path is None:
            return Path(self.mesh_path).resolve()
        project_root = self.source_path.parent.parent
        return (project_root / self.mesh_path).resolve()

    # ---- per-layer arrays (length n_layers) --------------------------------

    @property
    def n_layers(self) -> int:
        return len(self.layers)

    @property
    def E_Pa(self) -> np.ndarray: return self._E_Pa
    @property
    def nu(self) -> np.ndarray: return self._nu
    @property
    def alpha(self) -> np.ndarray: return self._alpha
    @property
    def phi(self) -> np.ndarray: return self._phi
    @property
    def k_m_m2(self) -> np.ndarray: return self._k_m
    @property
    def c_s_1_per_Pa(self) -> np.ndarray: return self._c_s
    @property
    def sigma_h_Pa(self) -> np.ndarray: return self._sigma_h_Pa
    @property
    def sigma_H_Pa(self) -> np.ndarray: return self._sigma_H_Pa
    @property
    def sigma_V_Pa(self) -> np.ndarray: return self._sigma_V_Pa

    @property
    def K_dr_Pa(self) -> np.ndarray:
        """Drained bulk modulus per layer: K_dr = E / (3 (1 - 2ν))."""
        return self._E_Pa / (3.0 * (1.0 - 2.0 * self._nu))

    @property
    def lambda_Pa(self) -> np.ndarray:
        """Lamé λ per layer."""
        nu = self._nu
        return self._E_Pa * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))

    @property
    def mu_lame_Pa(self) -> np.ndarray:
        """Lamé μ (shear modulus) per layer."""
        return self._E_Pa / (2.0 * (1.0 + self._nu))

    @property
    def inv_M_1_per_Pa(self) -> np.ndarray:
        """1/M = (α − φ) c_s + φ c_f per layer (Biot fluid storage)."""
        c_f = self.global_params["fluid"]["c_f_1_per_Pa"]
        return (self._alpha - self._phi) * self._c_s + self._phi * c_f

    # ---- layer assignment ---------------------------------------------------

    def layer_id_of_z(self, z: np.ndarray) -> np.ndarray:
        """Vectorized: return (n,) layer index for each z value.

        Iterates layers top-down; first matched wins (so z = layer boundary
        is assigned to the upper layer).
        """
        z_arr = np.atleast_1d(np.asarray(z, dtype=np.float64))
        out = np.full(z_arr.shape, -1, dtype=np.int64)
        for i in range(self.n_layers):
            zt = self._z_tops[i]
            zb = self._z_bots[i]
            mask = (z_arr <= zt) & (z_arr >= zb) & (out == -1)
            out[mask] = i
        if (out == -1).any():
            bad = z_arr[out == -1]
            raise ValueError(
                f"{(out==-1).sum()} z values outside all layers, "
                f"e.g. {bad[:5].tolist()}; domain z = "
                f"[{self._z_bots.min()}, {self._z_tops.max()}]"
            )
        return out

    def per_cell(self, prop: str, z: np.ndarray) -> np.ndarray:
        """Look up per-layer property and broadcast to per-z array.

        prop : name of a per-layer property on this dataclass, e.g.
               'E_Pa', 'nu', 'alpha', 'K_dr_Pa', 'k_m_m2', 'phi',
               'lambda_Pa', 'mu_lame_Pa', 'sigma_h_Pa', ...
        """
        per_layer = getattr(self, prop)
        if not isinstance(per_layer, np.ndarray):
            raise AttributeError(
                f"LayerConfig has no per-layer array '{prop}'"
            )
        return per_layer[self.layer_id_of_z(z)]

    # ---- BC helpers ---------------------------------------------------------

    @property
    def sigma_V_top_Pa(self) -> float:
        """σ_V magnitude at z = 0 (top of L1), for top-face Neumann traction."""
        return abs(float(self.bc.get("top", {}).get("value_MPa", -self._sigma_V_Pa[0]/1e6)))*1e6

    def corner_pin_specs(self) -> list[dict]:
        """Return BC corner pin list (location_xyz, fix=['ux','uy',...])."""
        return list(self.bc.get("corner_pins", []))

    # ---- diagnostics --------------------------------------------------------

    def summary(self) -> str:
        lines = [
            f"LayerConfig from {self.source_path}",
            f"  domain z = [{self._z_bots.min():.1f}, {self._z_tops.max():.1f}] m",
            f"  n_layers = {self.n_layers}",
        ]
        for i, L in enumerate(self.layers):
            lines.append(
                f"    L{i+1} {L.get('name', '')}: z ∈ "
                f"[{L['z_bot']:.0f}, {L['z_top']:.0f}], "
                f"E={self._E_Pa[i]/1e9:.1f} GPa, ν={self._nu[i]:.2f}, "
                f"α={self._alpha[i]:.2f}, φ={self._phi[i]:.3f}, "
                f"k_m={self._k_m[i]:.1e} m², "
                f"σ_h/H/V=({self._sigma_h_Pa[i]/1e6:.0f}/"
                f"{self._sigma_H_Pa[i]/1e6:.0f}/"
                f"{self._sigma_V_Pa[i]/1e6:.0f}) MPa"
            )
        lines.append(f"  BC scheme = {self.bc.get('scheme', '?')}")
        lines.append(f"  mesh = {self.mesh_path}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI smoke test
# ---------------------------------------------------------------------------

def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8")

    HERE = Path(__file__).parent
    cfg = LayerConfig.from_json(HERE / "config" / "layers.json")
    print(cfg.summary())

    # Sanity: classify a few z values
    print("\nlayer assignment spot-check:")
    test_z = np.array([0.0, -10.0, -20.0, -30.0, -40.0, -50.0, -60.0])
    ids = cfg.layer_id_of_z(test_z)
    for z, i in zip(test_z, ids):
        print(f"  z={z:+6.1f} m → layer {i+1} ({cfg.layers[i].get('name', '')})")

    # Try loading mesh and classifying all cells
    mesh_path = cfg.resolve_mesh_path()
    if mesh_path.exists():
        import pickle
        with open(mesh_path, "rb") as fh:
            mesh = pickle.load(fh)
        print(f"\nmesh {mesh_path.name}: {mesh.n_cells} cells, "
              f"{mesh.n_faces} faces")
        cell_layer = cfg.layer_id_of_z(mesh.cell_centers[:, 2])
        print("  cells per layer:")
        for i in range(cfg.n_layers):
            n = int((cell_layer == i).sum())
            print(f"    L{i+1}: {n} cells ({100.0*n/mesh.n_cells:.1f}%)")
        # Show per-cell E spread
        E_cell = cfg.per_cell("E_Pa", mesh.cell_centers[:, 2])
        print(f"  per-cell E: min={E_cell.min()/1e9:.1f} max={E_cell.max()/1e9:.1f} GPa, "
              f"unique={np.unique(E_cell).size}")
    else:
        print(f"\n[skip mesh check] {mesh_path} not found")


if __name__ == "__main__":
    main()
