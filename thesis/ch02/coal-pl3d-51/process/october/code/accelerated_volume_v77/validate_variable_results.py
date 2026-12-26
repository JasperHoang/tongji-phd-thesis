"""Validate portable single-fracture outputs without running a simulation.

The M benchmark is an independent similarity solution. The traction check is
only a consistency check: PyFrac normally derives channel pressure from width.
All tolerances below are project acceptance criteria, not upstream guarantees.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

from bootstrap import load_solver
from mesh_config import boundary_clear, make_mesh, depth_reference, source_coordinates as requested_source_coordinates

load_solver()
from pyfrac.HF_reference_solutions import M_vertex_solution
from pyfrac.mesh_obj.mesh import CartesianMesh
from pyfrac.properties import InjectionProperties

M_ERROR_LIMIT = 0.10
MASS_ERROR_LIMIT = 1e-3
TRACTION_ERROR_LIMIT = 1e-4
SEED_TRACTION_ERROR_LIMIT = 1e-7
PRESSURE_IDENTITY_ATOL_PA = 1e-7
SOLVER_KPRIME_SOURCE_ATOL_PA_SQRT_M = 1e-7
SOLVER_CPRIME_SOURCE_ATOL_M_SQRT_S = 1e-14
SOLVER_CELLWISE_EXPORT_KEYS = ("solver_kprime_pa_sqrt_m", "solver_kprime_from_function",
                              "solver_cprime_m_sqrt_s")


def channel_traction_r0(mesh: CartesianMesh, eprime: float, width: np.ndarray,
                        crack: np.ndarray, channel: np.ndarray) -> np.ndarray:
    """Evaluate the homogeneous isotropic R0 DD kernel in float64 blocks.

    Formula matches the four-corner integral in upstream
    solid/elasticity_kernels/isotropic_R0_elem.py. Only channel rows and
    fracture columns are allocated; tip-diagonal correction cannot affect
    these rows. This does not mutate the solver's compressed operator.
    """
    a, b = float(mesh.hx) / 2, float(mesh.hy) / 2
    source = np.asarray(mesh.CenterCoor[crack], dtype=np.float64)
    aperture = np.asarray(width[crack], dtype=np.float64)
    result = np.empty(channel.size, dtype=np.float64)
    factor = float(eprime) / (8 * np.pi)
    for start in range(0, channel.size, 128):
        stop = min(start + 128, channel.size)
        target = np.asarray(mesh.CenterCoor[channel[start:stop]], dtype=np.float64)
        x = target[:, None, 0] - source[None, :, 0]
        y = target[:, None, 1] - source[None, :, 1]
        kernel = np.zeros_like(x)
        for dx in (a - x, a + x):
            for dy in (b - y, b + y):
                kernel += np.hypot(dx, dy) / (dx * dy)
        result[start:stop] = (factor * kernel) @ aperture
    return result


def relative_l2(values: np.ndarray, reference: np.ndarray) -> float:
    denominator = float(np.linalg.norm(reference))
    numerator = float(np.linalg.norm(values - reference))
    return numerator / denominator if denominator > 0 else (0.0 if numerator == 0 else float("inf"))


def source_metadata_checks(state: dict, config: dict, mesh, *, required: bool = False) -> dict[str, bool]:
    """Audit exported source evidence against the configured fixed grid."""
    requested = np.asarray(requested_source_coordinates(config), dtype=float)
    indices = np.flatnonzero(np.all(np.isclose(mesh.CenterCoor, requested, rtol=0, atol=1e-8), axis=1))
    if len(indices) != 1:
        raise ValueError("Requested source does not match exactly one grid center")
    actual = mesh.CenterCoor[indices[0]]
    expected = {
        "depth_reference_m": depth_reference(config), "source_requested_xy_m": requested,
        "source_actual_xy_m": actual, "source_requested_x_m": requested[0],
        "source_actual_x_m": actual[0], "source_requested_depth_m": config["injection_depth_m"],
        "source_actual_depth_m": depth_reference(config)-actual[1], "source_element": int(indices[0]),
        "source_at_requested_coordinates": True,
    }
    present = set(expected).intersection(state)
    if not present and not required:
        return {}  # Old exports contain no source metadata; no new claim is made.
    if present != set(expected):
        return {"source_metadata_complete": False}
    matches = True
    for key, value in expected.items():
        saved = np.asarray(state[key])
        reference = np.asarray(value)
        if key == "source_element":
            good = saved.shape == () and saved.dtype.kind in "iu" and saved == value
        elif key == "source_at_requested_coordinates":
            good = saved.shape == () and saved.dtype.kind == "b" and bool(saved)
        else:
            good = (saved.shape == reference.shape and saved.dtype.kind in "iuf"
                    and np.all(np.isfinite(saved)) and np.allclose(saved, reference, rtol=0, atol=1e-8))
        matches = matches and bool(good)
    return {"source_metadata_complete": True, "source_metadata_matches_configured_grid": matches}


def m_seed_reference(mesh: CartesianMesh, eprime: float, config: dict) -> tuple[float, np.ndarray, np.ndarray]:
    """Reconstruct M using the same located source as the runner.

    A nominal zero coordinate can differ by machine precision from its mesh
    center. Near exactly R, the analytical opening is sensitive to that shift;
    the saved seed must be compared at its actual initialization coordinate.
    """
    injection = InjectionProperties(config["injection_rate_m3_s"], mesh,
                                    source_coordinates=requested_source_coordinates({"injection_depth_m": 0.0, **config}))
    source = np.asarray(injection.sourceCoordinates, dtype=np.float64)
    seed_time, _, _, width, _, _ = M_vertex_solution(
        eprime, config["injection_rate_m3_s"], 12*config["viscosity_pa_s"], mesh,
        inj_point=source, R=config["initial_radius_m"], required="110100")
    return float(seed_time), width, source


def seed_traction_r0(mesh: CartesianMesh, eprime: float, width: np.ndarray,
                     crack: np.ndarray, tip: np.ndarray, fill_tip: np.ndarray) -> np.ndarray:
    """Independent R0 integral plus the static seed's filling correction.

    Cell IDs are mapped explicitly; upstream EltCrack is not sorted. The
    correction belongs to each tip's own diagonal and cannot change channel
    rows. This checks the discrete initial condition, not LEFM equilibrium.
    """
    crack = np.asarray(crack, dtype=int)
    tip = np.asarray(tip, dtype=int)
    fill_tip = np.asarray(fill_tip, dtype=np.float64)
    if fill_tip.shape != tip.shape or np.unique(crack).size != crack.size:
        raise ValueError("Seed tip filling must match unique fracture cell IDs")
    rows = np.full(mesh.NumberOfElts, -1, dtype=int)
    rows[crack] = np.arange(crack.size)
    tip_rows = rows[tip]
    if np.any(tip_rows < 0):
        raise ValueError("A seed tip is outside the fractured footprint")
    traction = channel_traction_r0(mesh, eprime, width, crack, crack)
    a, b = float(mesh.hx) / 2, float(mesh.hy) / 2
    self_influence = eprime / (8 * np.pi) * 4 * np.hypot(a, b) / (a * b)
    r = np.maximum(fill_tip - 0.25, 0.1)
    traction[tip_rows] += self_influence * ((1-r) / r * np.pi / 4) * width[tip]
    return traction


def cellwise_solver_export_status(state: dict) -> dict:
    """Separate absent legacy coefficients from malformed partial new exports."""
    missing = [key for key in SOLVER_CELLWISE_EXPORT_KEYS if key not in state]
    if missing and len(missing) != len(SOLVER_CELLWISE_EXPORT_KEYS):
        raise ValueError(f"Cellwise solver-coefficient export is partial; missing: {missing}")
    exported = not missing
    return {"actual_coefficients_exported": exported, "actual_coefficients_checked": exported,
            "missing_fields": missing,
            "scope": ("检查实际导出的全网格 Kprime、Cprime 与函数型K标志；字段匹配不等于独立传播解验证。"
                      if exported else "旧导出没有实际求解器 Kprime/Cprime/函数型K标志；只保留原 σ/KIC/CL 检查，实际求解系数未验证。")}


def geology_state_checks(state: dict, mesh: CartesianMesh, geology, *, cellwise: bool = False) -> dict[str, bool]:
    """Audit saved SI material fields against the same pinned source bytes."""
    keys = ("stress_pa", "toughness_pa_sqrt_m", "carter_m_sqrt_s", "fluid_pressure_pa")
    for key in keys:
        if key not in state or np.asarray(state[key]).shape != (mesh.NumberOfElts,):
            raise ValueError(f"Frozen-geology export is missing a matching {key} vector")
    expected = geology.vector_fields(mesh.CenterCoor[:, 0], mesh.CenterCoor[:, 1])
    active = np.asarray(state["active"], dtype=bool)
    fluid = np.asarray(state["fluid_pressure_pa"], dtype=np.float64)
    stress = np.asarray(state["stress_pa"], dtype=np.float64)
    net = np.asarray(state["net_pressure_pa"], dtype=np.float64)
    checks = {
        "frozen_material_vectors_finite": bool(all(np.all(np.isfinite(state[key])) for key in keys[:3])),
        "frozen_stress_matches_source": bool(np.allclose(stress, expected["stress_pa"], rtol=0, atol=1e-7)),
        "frozen_toughness_matches_source": bool(np.allclose(state["toughness_pa_sqrt_m"], expected["toughness_pa_sqrt_m"], rtol=0, atol=1e-7)),
        "frozen_leakoff_matches_source": bool(np.allclose(state["carter_m_sqrt_s"], expected["carter_m_sqrt_s"], rtol=0, atol=1e-14)),
        "finite_active_fluid_pressure": bool(np.all(np.isfinite(fluid[active]))),
        # Accepted upstream states set this identity on all EltCrack, including
        # closed cells. It says nothing about physical validity of closed p.
        "active_pressure_identity": bool(np.allclose(fluid[active], stress[active]+net[active], rtol=0, atol=PRESSURE_IDENTITY_ATOL_PA)),
    }
    if getattr(geology, "settings", {}).get("provider") == "b106_vertical_hold_extended_parent":
        # The opt-in provider is new: unlike historical native-only archives,
        # its outputs must distinguish observed cells from both synthetic sides.
        provenance_keys = ("native_global_id", "native_grid_k", "baseline_donor_global_id",
                           "synthetic_extension", "synthetic_extension_side")
        for key in provenance_keys:
            if key not in state or np.asarray(state[key]).shape != (mesh.NumberOfElts,):
                raise ValueError(f"Vertical-extension export is missing a matching {key} vector")
            saved = np.asarray(state[key])
            required_kind = "b" if key == "synthetic_extension" else "iu"
            if saved.dtype.kind not in required_kind:
                raise ValueError(f"Vertical-extension {key} must preserve its boolean/integer type")
            checks[f"frozen_{key}_matches_source"] = bool(np.array_equal(saved, expected[key]))
    if cellwise and cellwise_solver_export_status(state)["actual_coefficients_exported"]:
        for key in ("solver_kprime_pa_sqrt_m", "solver_cprime_m_sqrt_s"):
            if np.asarray(state[key]).shape != (mesh.NumberOfElts,):
                raise ValueError(f"Cellwise solver export is missing a matching {key} vector")
        flag = np.asarray(state["solver_kprime_from_function"])
        if flag.shape != () or flag.dtype.kind != "b":
            raise ValueError("solver_kprime_from_function must be a scalar boolean")
        kprime = np.asarray(state["solver_kprime_pa_sqrt_m"], dtype=np.float64)
        cprime = np.asarray(state["solver_cprime_m_sqrt_s"], dtype=np.float64)
        checks.update({
            "solver_cellwise_coefficients_finite": bool(np.all(np.isfinite(kprime)) and np.all(np.isfinite(cprime))),
            "solver_cellwise_kprime_matches_frozen_source": bool(np.allclose(
                kprime, np.sqrt(32/np.pi)*expected["toughness_pa_sqrt_m"], rtol=0,
                atol=SOLVER_KPRIME_SOURCE_ATOL_PA_SQRT_M)),
            "solver_cellwise_cprime_matches_frozen_source": bool(np.allclose(
                cprime, 2*expected["carter_m_sqrt_s"], rtol=0,
                atol=SOLVER_CPRIME_SOURCE_ATOL_M_SQRT_S)),
            "solver_cellwise_kprime_function_disabled": not bool(flag),
        })
    return checks


def validate_geology_seed(results: Path, config: dict, summary: dict,
                          mesh: CartesianMesh, eprime: float, geology) -> dict:
    """Reconstruct the declared common seed and audit its saved equilibrium."""
    from pyfrac.fracture_obj.fracture_initialization import Geometry, get_survey_points, generate_footprint

    if config.get("seed_initialization") != "elastic_equilibrated_M_width":
        raise ValueError("Frozen-geology validation requires the declared elastic-equilibrated M-width seed")
    recorded = json.loads((results/"seed_checks.json").read_text(encoding="utf-8"))
    source_check = "source_at_requested_coordinates" if "source_at_requested_coordinates" in recorded else "source_at_origin"
    needed = {source_check, "opening_unchanged", "front_unchanged", "seed_time_unchanged",
              "elastic_traction_relative_l2", "elastic_traction_pass", "fluid_pressure_equals_stress_plus_net"}
    if not needed.issubset(recorded):
        raise ValueError("Seed checks are incomplete")
    with np.load(results/"seed_state.npz", allow_pickle=False) as archive:
        state = {key: archive[key] for key in archive.files}
    required = {"time_s", "x_m", "depth_m", "aperture_m", "net_pressure_pa", "active", "channel",
                "closed", "fully_traversed", "fill_fraction", "front_segments_m"}
    if not required.issubset(state):
        raise ValueError("Saved seed lacks required field and geometry vectors")
    for key in required.difference({"time_s", "front_segments_m"}):
        if np.asarray(state[key]).shape != (mesh.NumberOfElts,):
            raise ValueError(f"Saved seed {key} does not match configured mesh")
    z0 = depth_reference(config)
    width = np.asarray(state["aperture_m"], dtype=np.float64)
    active = np.asarray(state["active"], dtype=bool)
    channel = np.asarray(state["channel"], dtype=bool)
    tip = np.flatnonzero(active & ~channel)
    crack = np.flatnonzero(active)
    traction = seed_traction_r0(mesh, eprime, width, crack, tip, state["fill_fraction"][tip])
    error = relative_l2(traction, state["net_pressure_pa"][crack])
    m_time, m_width, source_coordinates = m_seed_reference(mesh, eprime, config)
    # This reconstructs the initializer's geometry, not a new propagation.
    geometry = Geometry("radial", radius=config["initial_radius_m"], center=requested_source_coordinates(config))
    survey, distance, inner = get_survey_points(geometry, mesh, source_coord=source_coordinates)
    footprint = generate_footprint(mesh, survey, inner, distance, "LS_continousfront")
    expected_active = np.zeros(mesh.NumberOfElts, dtype=bool)
    expected_channel = np.zeros_like(expected_active)
    expected_active[footprint[2]] = True
    expected_channel[footprint[0]] = True
    expected_fill = np.zeros(mesh.NumberOfElts, dtype=float)
    expected_fill[footprint[0]] = 1.0
    expected_fill[footprint[1]] = footprint[8]
    expected_front = np.asarray(footprint[10]).copy()
    expected_front[:, [1, 3]] = z0-expected_front[:, [1, 3]]
    saved_front = np.asarray(state["front_segments_m"], dtype=np.float64)
    seed_time = float(summary["seed_time_s"])
    seed_checks = {
        "recorded_seed_booleans_pass": bool(all(recorded[key] is True for key in needed if key != "elastic_traction_relative_l2")),
        "recorded_seed_checks_match_summary": recorded == summary.get("seed_checks"),
        "recorded_seed_residual_pass": bool(np.isfinite(recorded["elastic_traction_relative_l2"])
            and recorded["elastic_traction_relative_l2"] <= SEED_TRACTION_ERROR_LIMIT),
        "source_cell_at_requested_coordinates": bool(np.allclose(source_coordinates, requested_source_coordinates(config), rtol=0, atol=1e-8)),
        "seed_time_matches_summary_and_M_initializer": bool(np.isclose(float(state["time_s"]), seed_time, rtol=0, atol=1e-7)
            and np.isclose(seed_time, m_time, rtol=0, atol=1e-7)),
        "seed_mesh_coordinates_match": bool(np.allclose(state["x_m"], mesh.CenterCoor[:,0], rtol=0, atol=1e-9)
            and np.allclose(state["depth_m"], z0-mesh.CenterCoor[:,1], rtol=0, atol=1e-9)),
        "seed_prescribed_M_width_matches": bool(np.allclose(width, m_width, rtol=1e-13, atol=1e-15)),
        "seed_footprint_matches_initializer": bool(np.array_equal(active, expected_active) and np.array_equal(channel, expected_channel)
            and np.allclose(state["fill_fraction"], expected_fill, rtol=0, atol=1e-12)),
        "seed_front_matches_initializer": bool(saved_front.shape == expected_front.shape
            and np.allclose(saved_front, expected_front, rtol=0, atol=1e-10)),
        "seed_volume_matches_summary": bool(np.isclose(float(np.sum(width)*mesh.EltArea), summary["seed_volume_m3"], rtol=1e-12, atol=1e-14)),
        "seed_elastic_traction_consistent": bool(np.isfinite(error) and error <= SEED_TRACTION_ERROR_LIMIT),
        "seed_no_closed_or_traversed_cells": bool(not np.any(state["closed"]) and not np.any(state["fully_traversed"])),
    }
    cellwise = config.get("material_sampling") == "cellwise"
    seed_checks.update(source_metadata_checks(state, config, mesh,
        required="depth_reference_m" in config["mesh"] or source_check == "source_at_requested_coordinates"))
    seed_checks.update(geology_state_checks(state, mesh, geology, cellwise=cellwise))
    report = {"file": "seed_state.npz", "checks": seed_checks,
            "M_reference_source_coordinates_m": source_coordinates.tolist(),
            "elastic_traction_relative_l2": error,
            "elastic_traction_max_abs_pa": float(np.max(np.abs(traction-state["net_pressure_pa"][crack]))),
            "scope": "Saved common M opening/geometry with static tip-corrected R0 traction. Reconstructed initializer is not an independent propagation benchmark or prior heterogeneous injection history."}
    if cellwise:
        report["solver_material_coefficient_export"] = cellwise_solver_export_status(state)
    return report


def load_history(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("history.csv contains no accepted states")
    return rows


from volume_schedule import pumped


def validate(results: Path) -> dict:
    results = results.resolve()
    summary = json.loads((results / "summary.json").read_text(encoding="utf-8"))
    config = json.loads((results / "config.json").read_text(encoding="utf-8"))
    history = load_history(results / "history.csv")
    files = sorted(results.glob("state_*.npz"))
    if not files:
        raise ValueError("No exported state_*.npz files")
    params = config["mesh"]
    mesh = make_mesh(params)
    eprime = config["young_modulus_pa"] / (1 - config["poisson_ratio"] ** 2)
    z0 = depth_reference(config)
    seed_time = float(summary["seed_time_s"])
    initial_volume = float(summary["seed_volume_m3"])
    rate = float(config["injection_rate_m3_s"])
    checks: dict[str, bool] = {}
    needs_source_metadata = ("depth_reference_m" in params or "coordinates" in summary
                             or config.get("injection_x_m", 0.0) != 0)
    if needs_source_metadata:
        coordinate_path = results/"coordinate_metadata.json"
        checks["source_metadata_file_present"] = coordinate_path.is_file()
        metadata = json.loads(coordinate_path.read_text(encoding="utf-8")) if coordinate_path.is_file() else {}
        checks["source_metadata_matches_summary"] = bool(metadata and metadata == summary.get("coordinates"))
        checks.update(source_metadata_checks(metadata, config, mesh, required=True))
        checks.update({"summary:"+key: passed for key, passed in source_metadata_checks(
            summary.get("coordinates", {}), config, mesh, required=True).items()})
    geology = None
    seed_report = None
    if "geology" in config:
        from geology_factory import load_geology

        geology = load_geology(config, results/"config.json")
        ymin, ymax, xmin, xmax = mesh.physDomainLimits
        geology.assert_coverage(xmin-mesh.hx, xmax+mesh.hx, z0-ymax-mesh.hy, z0-ymin+mesh.hy)
        checks["solver_reported_no_failure"] = "failure" in summary and summary["failure"] is None
        seed_report = validate_geology_seed(results, config, summary, mesh, eprime, geology)
        checks.update({f"seed:{key}": passed for key, passed in seed_report["checks"].items()})
    recorded_errors = []
    recomputed_errors = []
    history_times = []
    for row in history:
        t = float(row["time_s"])
        history_times.append(t)
        injected = initial_volume + pumped(config, t, seed_time)
        error = abs(float(row["volume_m3"]) + float(row["leakoff_m3"]) - injected) / max(injected, 1e-15)
        recomputed_errors.append(error)
        recorded_errors.append(float(row["mass_relative_error"]))
    history_times_array = np.asarray(history_times)
    mass_errors = np.asarray(recomputed_errors)
    checks["history_time_strictly_increasing"] = bool(np.all(np.diff(history_times_array) > 0))
    checks["history_starts_at_seed"] = bool(np.isclose(history_times_array[0], seed_time, atol=1e-7, rtol=0))
    checks["finite_history_mass_balance"] = bool(np.all(np.isfinite(mass_errors)))
    checks["mass_balance_below_limit"] = bool(np.max(mass_errors) <= MASS_ERROR_LIMIT)
    checks["reported_mass_balance_matches_recomputation"] = bool(np.allclose(recorded_errors, mass_errors, atol=1e-10, rtol=1e-6))
    checks["final_time_reached"] = bool(summary["reached_final_time"] and np.isclose(
        history_times_array[-1], config["final_time_s"], atol=1e-7, rtol=0))
    is_m = config.get("benchmark") == "M"
    if is_m:
        stresses = [layer["stress_pa"] for layer in config["layers"]]
        checks["M_reference_assumptions"] = bool(all(layer["toughness_pa_sqrt_m"] == 0 and
            layer["carter_m_sqrt_s"] == 0 for layer in config["layers"]) and
            np.allclose(stresses, stresses[0], rtol=0, atol=0))
    state_reports = []
    state_times = []
    required = {"time_s", "nx", "ny", "hx_m", "hy_m", "x_m", "depth_m", "aperture_m",
                "net_pressure_pa", "active", "channel", "closed", "fully_traversed", "fill_fraction", "front_segments_m"}
    for path in files:
        with np.load(path, allow_pickle=False) as archive:
            missing = required.difference(archive.files)
            if missing:
                raise ValueError(f"{path.name} missing fields: {sorted(missing)}; re-export with current run.py")
            state = {key: archive[key] for key in archive.files}
        t = float(state["time_s"])
        state_times.append(t)
        width = np.asarray(state["aperture_m"], dtype=np.float64)
        pressure = np.asarray(state["net_pressure_pa"], dtype=np.float64)
        active = np.asarray(state["active"], dtype=bool)
        channel_mask = np.asarray(state["channel"], dtype=bool)
        closed = np.asarray(state["closed"], dtype=bool)
        fully_traversed = np.asarray(state["fully_traversed"], dtype=bool)
        fill = np.asarray(state["fill_fraction"], dtype=np.float64)
        front = np.asarray(state["front_segments_m"], dtype=np.float64)
        vector_keys = ("x_m", "depth_m", "aperture_m", "net_pressure_pa", "active", "channel", "closed", "fully_traversed", "fill_fraction")
        if any(np.asarray(state[key]).shape != (mesh.NumberOfElts,) for key in vector_keys):
            raise ValueError(f"{path.name}: fields do not match configured mesh size")
        if front.ndim != 2 or front.shape[1] != 4 or front.shape[0] == 0:
            raise ValueError(f"{path.name}: invalid front segments")
        field_checks = {
            "after_seed": bool(t > seed_time),
            "mesh_dimensions_match": bool(int(state["nx"]) == mesh.nx and int(state["ny"]) == mesh.ny),
            "mesh_spacing_matches": bool(np.isclose(float(state["hx_m"]), mesh.hx) and np.isclose(float(state["hy_m"]), mesh.hy)),
            "mesh_coordinates_match": bool(np.allclose(state["x_m"], mesh.CenterCoor[:, 0], atol=1e-9, rtol=0) and
                np.allclose(state["depth_m"], z0-mesh.CenterCoor[:, 1], atol=1e-9, rtol=0)),
            "finite_fields": bool(np.all(np.isfinite(width)) and np.all(np.isfinite(pressure[active])) and
                np.all(np.isfinite(fill)) and np.all(np.isfinite(front))),
            "nonnegative_aperture": bool(np.min(width) >= -1e-10),
            "fill_fraction_within_unit_interval": bool(np.all((fill >= -1e-10) & (fill <= 1 + 1e-10))),
            "mask_consistency": bool(np.all(~channel_mask | active) and np.all(~closed | active) and np.all(~fully_traversed | active) and
                np.allclose(fill[channel_mask], 1.0) and np.all(fill[~active] == 0)),
            "no_aperture_outside_fracture": bool(np.all(np.abs(width[~active]) <= 1e-10)),
            "boundary_clear": boundary_clear(np.column_stack((front[:,0], z0-front[:,1],
                                                              front[:,2], z0-front[:,3])), mesh),
        }
        if geology is not None:
            field_checks.update(geology_state_checks(state, mesh, geology,
                                                   cellwise=config.get("material_sampling") == "cellwise"))
        field_checks.update(source_metadata_checks(state, config, mesh, required=needs_source_metadata))
        crack = np.flatnonzero(active)
        open_channel = channel_mask & ~closed
        # Cells that the front traversed during this step retain the solver's
        # tip correction even though their exported status is now channel.
        # Validate the unmodified R0 relation only on stable channel rows.
        channel = np.flatnonzero(open_channel & ~fully_traversed)
        if channel.size == 0:
            raise ValueError(f"{path.name}: no open channel cells for traction check")
        traction = channel_traction_r0(mesh, eprime, width, crack, channel)
        traction_error = relative_l2(traction, pressure[channel])
        field_checks["channel_traction_consistency"] = bool(np.isfinite(traction_error) and traction_error <= TRACTION_ERROR_LIMIT)
        area = float(np.sum(fill) * mesh.EltArea)
        volume = float(np.sum(width) * mesh.EltArea)
        field_checks["positive_area_and_volume"] = bool(area > 0 and volume > 0)
        report = {"file": path.name, "time_s": t, "area_m2": area, "volume_m3": volume,
                  "open_channel_count": int(np.count_nonzero(open_channel)),
                  "stable_channel_count": int(channel.size),
                  "excluded_closed_cell_count": int(np.count_nonzero(channel_mask & closed)),
                  "excluded_fully_traversed_channel_count": int(np.count_nonzero(open_channel & fully_traversed)),
                  "excluded_fully_traversed_fraction_of_open_channel": float(np.count_nonzero(open_channel & fully_traversed)/np.count_nonzero(open_channel)),
                  "channel_traction_relative_l2": traction_error,
                  "channel_traction_max_abs_pa": float(np.max(np.abs(traction-pressure[channel]))),
                  "checks": field_checks}
        if geology is not None and config.get("material_sampling") == "cellwise":
            report["solver_material_coefficient_export"] = cellwise_solver_export_status(state)
        if is_m:
            _, radius_ref, _, width_ref, _, _ = M_vertex_solution(
                eprime, rate, 12*config["viscosity_pa_s"], mesh,
                inj_point=np.asarray(requested_source_coordinates(config)), t=t, required="110111")
            source_xy = np.asarray(requested_source_coordinates(config))
            rho = np.linalg.norm(mesh.CenterCoor-source_xy, axis=1) / radius_ref
            interior = (rho < 0.7) & channel_mask & ~closed
            center = int(np.argmin(np.linalg.norm(mesh.CenterCoor-source_xy, axis=1)))
            front_radii = np.hypot(front[:, [0, 2]]-source_xy[0], z0-front[:, [1, 3]]-source_xy[1])
            radius_mean = float(np.mean(front_radii))
            area_radius = float(np.sqrt(area / np.pi))
            radius_error = abs(radius_mean-radius_ref)/radius_ref
            area_radius_error = abs(area_radius-radius_ref)/radius_ref
            width_error = abs(width[center]-width_ref[center])/width_ref[center]
            interior_error = relative_l2(width[interior], width_ref[interior]) if np.any(interior) else float("inf")
            report["M_reference"] = {
                "radius_ref_m": float(radius_ref), "radius_mean_front_m": radius_mean,
                "radius_area_equivalent_m": area_radius,
                "radius_mean_relative_error": float(radius_error),
                "radius_area_relative_error": float(area_radius_error),
                "center_aperture_ref_m": float(width_ref[center]), "center_aperture_numerical_m": float(width[center]),
                "center_aperture_relative_error": float(width_error),
                "interior_aperture_relative_l2": float(interior_error), "interior_cell_count": int(np.count_nonzero(interior)),
            }
            field_checks["M_radius_mean"] = bool(radius_error <= M_ERROR_LIMIT)
            field_checks["M_radius_area"] = bool(area_radius_error <= M_ERROR_LIMIT)
            field_checks["M_center_aperture"] = bool(width_error <= M_ERROR_LIMIT)
            field_checks["M_interior_aperture"] = bool(interior_error <= M_ERROR_LIMIT)
        for key, value in field_checks.items():
            checks[f"{path.name}:{key}"] = value
        state_reports.append(report)
    expected_times = np.asarray(config["snapshot_times_s"], dtype=float)
    state_times_array = np.asarray(state_times)
    checks["all_requested_snapshots_exported"] = bool(all(np.any(np.isclose(state_times_array, target, atol=1e-7, rtol=0)) for target in expected_times))
    checks["final_snapshot_matches_final_time"] = bool(np.isclose(np.max(state_times_array), config["final_time_s"], atol=1e-7, rtol=0))
    result = {
        "passed": bool(all(checks.values())), "results_directory": str(results),
        "solver_commit": summary["solver_commit"], "benchmark": "M" if is_m else None,
        "thresholds": {"M_relative_error": M_ERROR_LIMIT, "mass_relative_error": MASS_ERROR_LIMIT,
                       "channel_traction_relative_l2": TRACTION_ERROR_LIMIT},
        "max_mass_relative_error_recomputed": float(np.max(mass_errors)),
        "accepted_history_row_count": len(history), "checks": checks, "states": state_reports,
        "limitations": [
            "容许误差是本项目设置的验收阈值，并非上游官方精度保证。",
            "channel 弹性残差只检查数据与独立重建核的一致性；默认求解器从 Cw 回算 channel 压力，不能用此项单独证明模型准确。",
            "移动 tip 的压力为流动系统未知量，未强制检查 tip 的 Cw-pNet；弹性检查排除 closed cells 与本时步 fully_traversed cells（后者仍带求解器的 tip 对角修正）。每帧报告排除数量和比例。",
            "质量守恒从已存在的 M 型圆形初始裂缝起算；体积使用完整网格平均开度，面积使用 FillF。",
            "M 开度参考采样于网格中心；尖端网格的体积平均开度未直接与中心参考对比，内域限定 rho<0.7。",
            "本文件执行单次算例验证，不宣称已经证明网格收敛。",
        ],
    }
    if seed_report is not None:
        result["seed"] = seed_report
        result["thresholds"].update({"seed_traction_relative_l2": SEED_TRACTION_ERROR_LIMIT,
                                     "pressure_identity_absolute_pa": PRESSURE_IDENTITY_ATOL_PA})
        result["limitations"].extend([
            "冻结地质检查重读经过哈希锁定的数组，并与导出的全网格 σ/KIC/CL 比较；它不验证随机场的现场真实性。",
            "种子只验证共同M开度、规定几何、体积和静态tip修正弹性；它不是异质地质下的LEFM前缘平衡或已求解的前期注入历史。",
            "pFluid=σ+pNet在active全域（含closed）只核验变量恒等式，不认证闭合单元压力的物理精度。",
        ])
        if config.get("material_sampling") == "cellwise":
            material_reports = [seed_report] + state_reports
            exported = [item["file"] for item in material_reports
                        if item["solver_material_coefficient_export"]["actual_coefficients_exported"]]
            missing = [item["file"] for item in material_reports
                       if not item["solver_material_coefficient_export"]["actual_coefficients_exported"]]
            result["solver_material_coefficient_export"] = {
                "files_with_actual_coefficients_checked": exported,
                "files_without_actual_coefficients_unchecked": missing,
                "all_seed_and_state_coefficients_exported_and_checked": not missing,
            }
            if exported:
                result["thresholds"].update({"solver_kprime_source_absolute_pa_sqrt_m": SOLVER_KPRIME_SOURCE_ATOL_PA_SQRT_M,
                                             "solver_cprime_source_absolute_m_sqrt_s": SOLVER_CPRIME_SOURCE_ATOL_M_SQRT_S})
            if missing:
                result["limitations"].append("旧导出未保存实际求解器 Kprime/Cprime/函数型K标志，未验证这些实际求解系数："
                                              + ", ".join(missing) + "。保存的 KIC/CL 不能代替实际 Kprime/Cprime 检查。")
            else:
                result["limitations"].append("cellwise 初态与各帧额外检查实际 Kprime=sqrt(32/pi)·源KIC、Cprime=2·源CL，以及函数型K标志为false；这仍是输入/求解系数一致性检查。")
    (results / "validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    lines = ["# 单缝结果验证", "", f"结果：{'通过' if result['passed'] else '未通过'}。",
             f"已核验 {len(history)} 个接受时步和 {len(state_reports)} 个导出时刻。",
             f"独立重算的最大质量相对误差：{result['max_mass_relative_error_recomputed']:.6g}。", "",
             "| 时间 (s) | stable channel 数量 | 排除的刚穿过前沿网格（占 open channel） | 弹性相对 L2 残差 | 足迹面积 (m²) | 裂缝体积 (m³) |",
             "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for item in state_reports:
        lines.append(f"| {item['time_s']:.6g} | {item['stable_channel_count']} | {item['excluded_fully_traversed_channel_count']} "
                     f"({item['excluded_fully_traversed_fraction_of_open_channel']:.2%}) | {item['channel_traction_relative_l2']:.6g} | "
                     f"{item['area_m2']:.6g} | {item['volume_m3']:.6g} |")
    if seed_report is not None:
        lines.extend(["", f"独立重建初始种子的tip修正弹性L2残差：{seed_report['elastic_traction_relative_l2']:.6g}。",
                      "已重新核验冻结材料字段、全部active压力变量恒等式，以及保存的种子与规定M初态。"])
    if is_m:
        lines.extend(["", "| 时间 (s) | 参考半径 (m) | 轮廓平均半径误差 | 面积等效半径误差 | 中心开度误差 | 内域开度 L2 误差 |",
                      "| ---: | ---: | ---: | ---: | ---: | ---: |"])
        for item in state_reports:
            ref = item["M_reference"]
            lines.append(f"| {item['time_s']:.6g} | {ref['radius_ref_m']:.6g} | {ref['radius_mean_relative_error']:.2%} | "
                         f"{ref['radius_area_relative_error']:.2%} | {ref['center_aperture_relative_error']:.2%} | {ref['interior_aperture_relative_l2']:.2%} |")
    failed = [key for key, passed in checks.items() if not passed]
    if failed:
        lines.extend(["", "未通过的检查：", ""] + [f"- {key}" for key in failed])
    lines.extend(["", "判读范围：", ""] + [f"- {note}" for note in result["limitations"]])
    lines.extend(["", "参考函数：PyFrac `HF_reference_solutions.M_vertex_solution`。弹性核：均质各向同性 R0 矩形位移不连续单元。", ""])
    (results / "验证结果.md").write_text("\n".join(lines), encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = validate(args.results)
    except (OSError, ValueError, KeyError, TypeError) as error:
        # Preserve useful failure evidence for legacy trial exports that lack
        # newly required masks. Do not invent masks or declare elasticity
        # verified; mass conservation can still be assessed independently.
        failure: dict = {"passed": False, "validation_completed": False, "error": str(error),
                         "results_directory": str(args.results.resolve()),
                         "note": "验证未完成；缺失字段未补造，弹性与其他未完成检查不能视为通过。"}
        try:
            summary = json.loads((args.results / "summary.json").read_text(encoding="utf-8"))
            config = json.loads((args.results / "config.json").read_text(encoding="utf-8"))
            rows = load_history(args.results / "history.csv")
            errors = []
            for row in rows:
                injected = float(summary["seed_volume_m3"]) + pumped(config, float(row["time_s"]), summary["seed_time_s"])
                errors.append(abs(float(row["volume_m3"])+float(row["leakoff_m3"])-injected)/max(injected, 1e-15))
            maximum = float(np.max(errors))
            if np.isfinite(maximum):
                failure["max_mass_relative_error_recomputed"] = maximum
                failure["mass_relative_error_limit"] = MASS_ERROR_LIMIT
                failure["mass_balance_passed"] = maximum <= MASS_ERROR_LIMIT
            (args.results / "validation_failed.json").write_text(json.dumps(failure, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            lines = ["# 单缝结果验证：未完成", "", str(error), "", failure["note"], ""]
            if "max_mass_relative_error_recomputed" in failure:
                lines.extend([f"独立重算的最大质量相对误差：{maximum:.6g}（{maximum:.4%}）；验收阈值 {MASS_ERROR_LIMIT:.2%}。",
                              f"质量检查：{'通过' if failure['mass_balance_passed'] else '未通过'}。", ""])
            (args.results / "验证结果.md").write_text("\n".join(lines), encoding="utf-8")
        except (OSError, ValueError, KeyError, TypeError):
            # The original diagnostic remains meaningful if even the minimal
            # mass-balance inputs are unavailable or the directory unwritable.
            pass
        print(f"Validation could not finish: {error}", file=sys.stderr)
        return 2
    failed = [key for key, passed in report["checks"].items() if not passed]
    print(json.dumps({"passed": report["passed"], "max_mass_relative_error": report["max_mass_relative_error_recomputed"],
                      "failed_checks": failed}, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
