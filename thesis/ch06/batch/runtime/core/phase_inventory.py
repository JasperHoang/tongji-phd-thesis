"""Common phase mass inventory; volumetric strain enters pore volume once."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from numerics import StepRejected


def densities(p: np.ndarray, p_ref: float, rp) -> tuple[np.ndarray, np.ndarray]:
    exponents = np.stack((rp.c_w*(p-p_ref), rp.c_o*(p-p_ref)))
    if not np.isfinite(exponents).all() or np.max(np.abs(exponents), initial=0) > 50:
        raise StepRejected("Fluid density outside the validated pressure range")
    return rp.rho_w*np.exp(exponents[0]), rp.rho_o*np.exp(exponents[1])


@dataclass(frozen=True)
class PhaseInventory:
    water: np.ndarray
    oil: np.ndarray

    @classmethod
    def evaluate(cls, pressure: np.ndarray, saturation: np.ndarray,
                 pore_volume: np.ndarray, p_ref: float, rp) -> "PhaseInventory":
        if (pore_volume <= 0).any() or not np.isfinite(pore_volume).all():
            raise StepRejected("Nonpositive pore volume; revise step or constitutive data")
        if not np.isfinite(saturation).all() or ((saturation < 0) | (saturation > 1)).any():
            raise StepRejected("Saturation outside [0,1]; no clipping is permitted")
        rw, ro = densities(pressure, p_ref, rp)
        return cls(rw*saturation*pore_volume, ro*(1-saturation)*pore_volume)

    def total(self) -> np.ndarray:
        return np.array([self.water.sum(), self.oil.sum()])


def matrix_pore_volume(mesh, materials, B, u: np.ndarray, u_ref: np.ndarray,
                       p: np.ndarray, p_ref: float) -> np.ndarray:
    return (mesh.cell_volumes*(materials.phi0 + materials.pore_compressibility*(p-p_ref))
            + materials.alpha*(B @ (u-u_ref)))


def water_saturation_from_balance(old: PhaseInventory, pressure: np.ndarray,
                                  pore_volume: np.ndarray, water_out: np.ndarray,
                                  dt: float, p_ref: float, rp) -> np.ndarray:
    """Recover S_w from its mass balance using the updated rho*PV."""
    rw, _ = densities(pressure, p_ref, rp)
    if (pore_volume <= 0).any() or not np.isfinite(pore_volume).all():
        raise StepRejected("Nonpositive pore volume")
    sw = (old.water-dt*water_out)/(rw*pore_volume)
    if not np.isfinite(sw).all() or ((sw < 0) | (sw > 1)).any():
        raise StepRejected("Trial saturation outside [0,1]; reduce time step")
    return sw


def draining_surface_inventory(old: PhaseInventory, inflow_w: np.ndarray,
                               inflow_o: np.ndarray, pressure: np.ndarray,
                               pore_volume: np.ndarray, dt: float, p_ref: float,
                               rp, injection_saturation: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Implicit perfectly mixed full-surface BHP collector, one per triangle.

    Surface production is the reaction of its two phase mass equations.
    Positive mass rate leaves the fracture. Reverse flow uses the specified
    injection saturation. No well index or trajectory is introduced.
    """
    from relperm import fw
    rw, ro = densities(pressure, p_ref, rp)
    vw = (old.water + dt*inflow_w)/rw
    vo = (old.oil + dt*inflow_o)/ro
    vout = vw + vo - pore_volume
    lo = np.zeros_like(vw)
    hi = np.ones_like(vw)
    producing = vout >= 0
    # f(S) = PV*S + f_w(S)*Vout - Vw is monotone on [0,1].
    if ((vw < 0) | (vo < 0) | (pore_volume <= 0)).any():
        raise StepRejected("Surface phase inventory depleted in trial step")
    for _ in range(55):
        mid = (lo+hi)/2
        f = pore_volume*mid + fw(mid, rp)*np.maximum(vout, 0) - vw
        hi = np.where(f > 0, mid, hi)
        lo = np.where(f <= 0, mid, lo)
    sw = np.where(producing, (lo+hi)/2, (vw-injection_saturation*vout)/pore_volume)
    inventory = PhaseInventory.evaluate(pressure, sw, pore_volume, p_ref, rp)
    qw = (old.water + dt*inflow_w-inventory.water)/dt
    qo = (old.oil + dt*inflow_o-inventory.oil)/dt
    return sw, qw, qo
