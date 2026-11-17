"""Explicit cell-center domain bounds shared by runners and validators."""
from __future__ import annotations

import numpy as np


def depth_reference(config: dict) -> float:
    """Absolute depth at PyFrac y=0; legacy cases center it on the source."""
    value = float(config.get("mesh", {}).get("depth_reference_m", config["injection_depth_m"]))
    if not np.isfinite(value):
        raise ValueError("mesh.depth_reference_m must be finite")
    return value


def source_coordinates(config: dict) -> list[float]:
    """Requested source in the fixed PyFrac coordinate system."""
    x = float(config.get("injection_x_m", 0.0))
    depth = float(config["injection_depth_m"])
    if not np.all(np.isfinite([x, depth])):
        raise ValueError("Injection coordinates must be finite")
    return [x, depth_reference(config) - depth]


def center_bounds(params: dict) -> tuple[list[float], list[float]]:
    bounds = []
    for axis, half_key in (("x", "half_length_m"), ("y", "half_height_m")):
        key = f"{axis}_bounds_m"
        if key in params:
            pair = np.asarray(params[key], dtype=float)
            if half_key in params:
                raise ValueError(f"Specify either {key} or {half_key}, not both.")
        else:
            half = float(params[half_key])
            pair = np.asarray([-half, half])
        if pair.shape != (2,) or not np.all(np.isfinite(pair)) or pair[0] >= pair[1]:
            raise ValueError(f"Invalid {axis} cell-center bounds.")
        bounds.append(pair.tolist())
    return bounds[0], bounds[1]


def make_mesh(params: dict):
    from pyfrac.mesh_obj.mesh import CartesianMesh

    x, y = center_bounds(params)
    return CartesianMesh(x, y, int(params["nx"]), int(params["ny"]))


def boundary_clear(front_xy: np.ndarray, mesh) -> bool:
    """Require a cell-center spacing margin on every physical side."""
    ymin, ymax, xmin, xmax = np.asarray(mesh.domainLimits, dtype=float)
    x, y = front_xy[:, [0, 2]], front_xy[:, [1, 3]]
    return bool(x.min() > xmin + mesh.hx and x.max() < xmax - mesh.hx
                and y.min() > ymin + mesh.hy and y.max() < ymax - mesh.hy)
