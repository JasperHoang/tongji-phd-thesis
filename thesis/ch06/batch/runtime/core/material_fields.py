"""Immutable, validated SI material fields shared by every V6 equation."""
from __future__ import annotations
from dataclasses import dataclass, fields
import numpy as np


@dataclass(frozen=True)
class MaterialFields:
    E: np.ndarray
    nu: np.ndarray
    alpha: np.ndarray
    phi0: np.ndarray
    grain_compressibility: np.ndarray
    permeability_tensor: np.ndarray

    def __post_init__(self) -> None:
        n = np.asarray(self.E).size
        for f in fields(self):
            a = np.array(getattr(self, f.name), dtype=float, copy=True)
            shape = (n, 3, 3) if f.name == "permeability_tensor" else (n,)
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError(f"Invalid {f.name}: expected finite {shape}")
            a.setflags(write=False)
            object.__setattr__(self, f.name, a)
        if (self.E <= 0).any() or ((self.nu <= -1) | (self.nu >= .5)).any():
            raise ValueError("Need E > 0 and -1 < nu < 0.5")
        if ((self.phi0 <= 0) | (self.phi0 >= 1)).any():
            raise ValueError("Need 0 < phi0 < 1")
        if ((self.alpha < self.phi0) | (self.alpha > 1)).any():
            raise ValueError("Need phi0 <= alpha <= 1 for this storage model")
        if (self.grain_compressibility < 0).any():
            raise ValueError("Negative grain compressibility")
        k = self.permeability_tensor
        scale = np.max(np.abs(k), axis=(1, 2))
        if (np.max(np.abs(k - k.transpose(0, 2, 1)), axis=(1, 2)) > 1e-12*scale).any():
            raise ValueError("Permeability tensors must be symmetric")
        if (np.linalg.eigvalsh(k) <= 0).any():
            raise ValueError("Permeability tensors must be positive definite")

    @property
    def K_dr(self) -> np.ndarray:
        return self.E / (3 * (1 - 2*self.nu))

    @property
    def lame_lambda(self) -> np.ndarray:
        return self.E*self.nu / ((1+self.nu)*(1-2*self.nu))

    @property
    def lame_mu(self) -> np.ndarray:
        return self.E / (2*(1+self.nu))

    @property
    def pore_compressibility(self) -> np.ndarray:
        return (self.alpha - self.phi0)*self.grain_compressibility

    @classmethod
    def from_config(cls, cfg, mesh) -> "MaterialFields":
        z = mesh.cell_centers[:, 2]
        lid = cfg.layer_id_of_z(z)
        tensors = []
        for layer in cfg.layers:
            flow = layer["flow"]
            tensors.append(flow.get("permeability_tensor_m2", np.eye(3)*flow["k_m_m2"]))
        return cls(cfg.per_cell("E_Pa", z), cfg.per_cell("nu", z),
                   cfg.per_cell("alpha", z), cfg.per_cell("phi", z),
                   cfg.per_cell("c_s_1_per_Pa", z), np.asarray(tensors)[lid])

    def audit(self) -> dict:
        implied = 1 - self.K_dr*self.grain_compressibility
        return {"n_cells": len(self.E), "alpha_range": [float(self.alpha.min()), float(self.alpha.max())],
                "phi_range": [float(self.phi0.min()), float(self.phi0.max())],
                "max_alpha_vs_single_grain_identity_difference": float(np.max(np.abs(self.alpha-implied))),
                "biot_identity_policy": "report engineering inputs; do not silently recalibrate"}
