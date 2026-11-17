"""Contact release using total elastic traction, with existing width bounds.

The nonnegative contact reaction is lambda = sigma + Cw + boundary - pFluid.
This changes the old stress-only/once-per-cell rule; it is not pressure clipping.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np


def traction_for_contact(C, width, crack, solved, contact, sigma, boundary=None):
    contact = np.asarray(contact, dtype=int)
    if not len(contact):
        return np.empty(0, dtype=float)
    if hasattr(C, '_set_domain_and_codomain_IDX'):
        try:
            C._set_domain_and_codomain_IDX(crack, contact)
            result = np.asarray(C._matvec(width[crack]), dtype=float) + sigma[contact]
        finally:
            # The caller just evaluated channel pressure with this exact mapping.
            C._set_domain_and_codomain_IDX(crack, solved)
    else:
        result = np.asarray(C[np.ix_(contact, crack)] @ width[crack]) + sigma[contact]
    if boundary is not None:
        result = result + np.asarray(boundary.last_traction)[contact]
    return result


def release_ids(contact, pressure, traction):
    ids = np.asarray(contact, dtype=int)
    pressure = np.asarray(pressure, dtype=float)
    traction = np.asarray(traction, dtype=float)
    if pressure.shape != traction.shape or pressure.shape != ids.shape:
        raise ValueError('Contact identity and traction shapes differ')
    if not np.all(np.isfinite(pressure)) or not np.all(np.isfinite(traction)):
        raise ValueError('Nonfinite contact pressure or elastic traction')
    # Arithmetic allowance only, at stress scale; no MPa-scale physical tolerance.
    tolerance = 128*np.finfo(float).eps*np.maximum(1., np.abs(pressure)+np.abs(traction))
    return ids[pressure-traction > tolerance], tolerance


def make_reopening_observer(output: Path):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)

    def reopen(C, width, crack, solved, contact, pf, mat, boundary, old_time, dt, iteration):
        ids = np.asarray(contact, dtype=int)
        traction = traction_for_contact(C, width, crack, solved, ids, mat.SigmaO, boundary)
        selected, tolerance = release_ids(ids, pf[ids], traction)
        reaction = traction-pf[ids]
        row = {'old_time_s': float(old_time), 'dt_s': float(dt), 'iteration': int(iteration),
               'contact_ids': ids.tolist(), 'total_elastic_traction_pa': traction.tolist(),
               'fluid_pressure_pa': pf[ids].tolist(), 'reaction_pa': reaction.tolist(),
               'arithmetic_tolerance_pa': tolerance.tolist(), 'release_ids': selected.tolist(),
               'pressure_clipped': False, 'once_only_release_limit': False}
        with (output/'iterations.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, allow_nan=False)+'\n')
        return selected

    return reopen
