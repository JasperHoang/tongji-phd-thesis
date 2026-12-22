"""Deterministic synthetic grids; never substitutes for the production mesh."""
from __future__ import annotations
from copy import deepcopy
from itertools import permutations
import numpy as np
from layer_config import LayerConfig
from mesh import _build_face_topology
from mesh_tools import from_arrays


def box_mesh(n: int = 4, length: float = 4., fracture: bool = True,
             skew: float = 0.):
    nodes = np.array([(i, j, k-n) for i in range(n+1) for j in range(n+1) for k in range(n+1)], dtype=float)*length/n
    def node(i, j, k):
        return (i*(n+1)+j)*(n+1)+k
    tets = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                for ordering in permutations(range(3)):
                    v = np.array([i, j, k])
                    local = [node(*v)]
                    for axis in ordering:
                        v[axis] += 1
                        local.append(node(*v))
                    tets.append(local)
    tets = np.asarray(tets, dtype=np.int64)
    fn, fc, _ = _build_face_topology(tets)
    xyz = nodes[fn]
    centers = xyz.mean(axis=1)
    mask = ((fc[:, 1] >= 0) & np.all(np.isclose(xyz[:, :, 0], length/2), axis=1)
            & (centers[:, 1] > length/4) & (centers[:, 1] < 3*length/4)
            & (centers[:, 2] > -3*length/4) & (centers[:, 2] < -length/4))
    triangles = fn[mask] if fracture else np.empty((0, 3), dtype=np.int64)
    # Interior perturbation leaves planar outer boundaries and fracture plane.
    if skew:
        inside = np.all((nodes > nodes.min(axis=0)+1e-10) & (nodes < nodes.max(axis=0)-1e-10), axis=1)
        perturb = np.random.default_rng(632).uniform(-skew, skew, size=nodes.shape)
        perturb[np.isclose(nodes[:, 0], length/2), 0] = 0
        nodes[inside] += perturb[inside]
    return from_arrays(nodes, tets, triangles, .003)


def synthetic_config(cfg: LayerConfig, length: float = 4.) -> LayerConfig:
    layers = deepcopy(cfg.layers)
    for i, layer in enumerate(layers):
        layer["z_top"] = -i*length/len(layers)
        layer["z_bot"] = -(i+1)*length/len(layers)
        layer["thickness_m"] = length/len(layers)
        layer["flow"]["k_m_m2"] *= 1000  # declared synthetic short-time benchmark
        layer["flow"].pop("permeability_tensor_m2", None)
    boundary = deepcopy(cfg.bc)
    boundary["corner_pins"] = [{"location_xyz": [0, 0, -length], "fix": ["ux", "uy"]},
                                {"location_xyz": [length, 0, -length], "fix": ["uy"]}]
    return LayerConfig({"x_bounds": [0, length], "y_bounds": [0, length], "z_bounds": [-length, 0]},
                        layers, deepcopy(cfg.global_params), boundary, "synthetic")
