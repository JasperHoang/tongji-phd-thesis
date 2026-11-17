"""Causal first-order Cartesian FMM with a keyed lazy priority queue.

This replaces numerical distance extension only. Fixed ribbon values, mesh,
front reconstruction and its signed-increment rejection remain unchanged.
An outward solve and an inward solve can share one object: values outside the
current domain are retained for the caller, but cannot enter its stencil.
"""
from __future__ import annotations

import hashlib
import heapq
import importlib
import json
from pathlib import Path

import numpy as np


def calc_ls(self, ids, mesh):
    ids = np.atleast_1d(ids).astype(int, copy=False)
    neighbors = self.neiElems[ids]
    values = np.where(self.Status[neighbors] == 1, self.LS[neighbors], np.inf)
    a = values[:, :2].min(axis=1)
    b = values[:, 2:].min(axis=1)
    hx, hy = float(mesh.hx), float(mesh.hy)
    result = np.minimum(a + hx, b + hy)
    both = np.isfinite(a) & np.isfinite(b)
    if both.any():
        aa, bb = a[both], b[both]
        # Translate the quadratic to avoid cancellation for nonzero seeds.
        lo = np.minimum(aa, bb)
        ax, by = aa - lo, bb - lo
        ix, iy = 1. / hx**2, 1. / hy**2
        A = ix + iy
        B = ax * ix + by * iy
        disc = B**2 - A * (ax**2 * ix + by**2 * iy - 1.)
        root = lo + (B + np.sqrt(np.maximum(disc, 0.))) / A
        causal = (disc >= 0.) & (root >= np.maximum(aa, bb))
        result[both] = np.where(causal, root, result[both])
    return [result, ids]


def solve_fmm(self, known, to_evaluate, mesh):
    seeds, seed_ids = np.asarray(known[0], float), np.asarray(known[1], int)
    domain = np.unique(np.r_[np.asarray(to_evaluate, int), seed_ids])
    if (seeds.ndim != 1 or seed_ids.ndim != 1 or seeds.size != seed_ids.size
            or len(np.unique(seed_ids)) != len(seed_ids) or not np.all(np.isfinite(seeds))
            or domain.size == 0 or domain.min() < 0 or domain.max() >= len(self.LS)):
        raise ValueError('Invalid fixed FMM seeds or domain')
    self.Status[:] = -2
    self.Status[domain] = -1
    self.LS[domain] = np.inf
    self.LS[seed_ids] = seeds
    self.Status[seed_ids] = 1
    self.heapStruct = []

    def update(ids):
        ids = np.unique(np.asarray(ids, int))
        ids = ids[(self.Status[ids] == -1) | (self.Status[ids] == 0)]
        if not len(ids):
            return
        values, ids = self.calcLs(ids, mesh)
        for value, cell in zip(values, ids):
            if value < self.LS[cell]:
                self.LS[cell] = value
                self.Status[cell] = 0
                heapq.heappush(self.heapStruct, (float(value), int(cell)))

    update(self.neiElems[seed_ids].ravel())
    while self.heapStruct:
        value, cell = heapq.heappop(self.heapStruct)
        if self.Status[cell] != 0 or value != self.LS[cell]:
            continue  # Obsolete key for this same cell, never another cell.
        self.Status[cell] = 1
        update(self.neiElems[cell])
    if np.any(self.Status[domain] == -1):
        raise ValueError('FMM domain contains cells disconnected from fixed seeds')


class OrderedFMM:
    def __init__(self, output):
        self.output = Path(output)
        self.originals = None

    def install(self):
        module = importlib.import_module('pyfrac.level_set.FMM')
        if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != '54c731bcd5787e4d2629aaa9d7d903908d452e885ba13b957ac1fff9cd11a227':
            raise RuntimeError('Unrecognized native FMM source')
        cls = module.fmm
        self.output.mkdir(parents=True, exist_ok=False)
        self.originals = cls, cls.calcLs, cls.solveFMM
        cls.calcLs, cls.solveFMM = calc_ls, solve_fmm
        (self.output / 'model.json').write_text(json.dumps({
            'native_file': str(module.__file__),
            'native_sha256': hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest(),
            'implementation_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'accepted_neighbors_only': True, 'causal_upwind_root': True,
            'lazy_keyed_priority_queue': True, 'reset_domain_status_each_solve': True,
            'fixed_seeds_modified': False, 'signed_increments_clipped': False,
            'physical_parameters_changed_by_FMM': False,
        }, indent=2), encoding='utf-8')
        return self

    def uninstall(self):
        if self.originals is not None:
            cls, calc, solve = self.originals
            if cls.calcLs is not calc_ls or cls.solveFMM is not solve_fmm:
                raise RuntimeError('Foreign FMM mutation')
            cls.calcLs, cls.solveFMM = calc, solve
            self.originals = None
