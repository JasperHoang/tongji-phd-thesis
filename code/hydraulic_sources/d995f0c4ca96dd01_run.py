"""Run a single planar hydraulic fracture using the pinned PyFrac source.

Coordinates: upstream y is upward; depth = mesh depth reference - y.
All numerical inputs and exports use SI units. Width is the whole aperture.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import logging
import os
from pathlib import Path
import platform
import shutil
import time
import traceback

import numpy as np

from bootstrap import COMMIT, ROOT, load_solver
from mesh_config import boundary_clear, center_bounds, depth_reference, make_mesh, source_coordinates
from solver_compat import COMPATIBILITY_NOTE, keep_matvec_vector
from output_history import AcceptedOutputHistory

load_solver()
from pyfrac.mesh_obj.mesh import CartesianMesh
from pyfrac.solid.solid_prop import MaterialProperties
from pyfrac.fluid.fluid_prop import FluidProperties
from pyfrac.properties import InjectionProperties, SimulationProperties
from pyfrac.fracture_obj.fracture import Fracture
from pyfrac.fracture_obj.fracture_initialization import Geometry, InitializationParameters
from pyfrac.controller import Controller
from pyfrac.solid.elasticity_isotropic import load_isotropic_elasticity_matrix_toepliz


def finalize_adapters(output_dir, metrics, adapters, primary_failure=None):
    """Attempt every restore, retaining the solver error if cleanup also fails."""
    errors = []
    reports = {}

    def attempt(name, action, operation):
        try:
            return operation()
        except BaseException as error:
            errors.append({"adapter": name, "action": action,
                           "type": type(error).__name__, "message": str(error)})
            return None

    # Caller supplies reverse installation order (scheduler before front guard).
    for name, adapter in adapters:
        reports[name] = None
        if adapter is None:
            continue
        reports[name] = attempt(name, "report", adapter.report)
        if name not in {"gpu_elasticity", "ehl_operator_cache", "active_index_cache"}:
            attempt(name, "export", lambda a=adapter, n=name: a.export(output_dir / f"{n}.json"))
        attempt(name, "uninstall", adapter.uninstall)
    metrics.update({name: reports.get(name) for name in ("gpu_elasticity", "ehl_operator_cache", "active_index_cache")})
    metrics["cleanup_errors"] = errors
    attempt("compute_backend", "export", lambda: (output_dir / "compute_backend.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"))
    if errors:
        detail = "Adapter cleanup failed: " + json.dumps(errors, ensure_ascii=False)
        if primary_failure is None:
            primary_failure = RuntimeError(detail)
        else:
            primary_failure.add_note(detail)
    return primary_failure, reports


def record_run_provenance(output_dir: Path, config_path: Path) -> None:
    """Retain the exact launch sources alongside fresh, separate run evidence."""
    snapshot_dir = output_dir / "source_snapshot"
    snapshot_dir.mkdir()
    sources = []
    for name in ("run.py", "bootstrap.py", "mesh_config.py", "solver_compat.py",
                 "geology.py", "mapped_geology.py", "geology_factory.py", "tabulated_geology.py",
                 "front_state_consistency.py", "cellwise_material_adapter.py",
                 "output_history.py", "scheduled_time_steps.py", "validate_results.py",
                 "ehl_operator_cache.py", "gpu_elasticity.py", "b106_geology.py", "b106_extended_geology.py",
                 "active_index_cache.py"):
        path = ROOT / name
        snapshot = snapshot_dir / name
        shutil.copy2(path, snapshot)
        sources.append({"path": str(path.resolve()), "snapshot_path": str(snapshot.resolve()),
                        "sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest()})
    provenance = {
        "recorded_local": datetime.now().astimezone().isoformat(),
        "record_note": "Launch-time source copies before material initialization and PDE run.",
        "solver_commit": COMMIT, "python": platform.python_version(),
        "packages": {name: version(name) for name in ("numpy", "scipy", "numba")},
        "threads": {key: os.environ.get(key) for key in ("NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")},
        "config_source": {"path": str(config_path.resolve()),
                          "sha256": hashlib.sha256(config_path.read_bytes()).hexdigest()},
        "code_files": sources,
    }
    try:
        provenance["packages"]["cupy"] = version("cupy")
    except PackageNotFoundError:
        pass
    (output_dir / "run_provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")


def read_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    layers = config["layers"]
    if not layers or not (config["young_modulus_pa"] > 0 and -1 < config["poisson_ratio"] < 0.5):
        raise ValueError("Invalid elastic material or missing layers.")
    for key in ("viscosity_pa_s", "injection_rate_m3_s", "initial_radius_m", "final_time_s"):
        if not np.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"{key} must be positive")
    for idx, layer in enumerate(layers):
        if layer["top_depth_m"] >= layer["bottom_depth_m"]:
            raise ValueError("Layer depths must increase downward.")
        if idx and not np.isclose(layer["top_depth_m"], layers[idx-1]["bottom_depth_m"], rtol=0, atol=1e-8):
            raise ValueError("Layers must be ordered, contiguous, and non-overlapping.")
        if layer["toughness_pa_sqrt_m"] < 0 or layer["carter_m_sqrt_s"] < 0:
            raise ValueError("Toughness and leakoff cannot be negative.")
        if "young_modulus_pa" in layer or "poisson_ratio" in layer:
            raise ValueError("This kernel requires uniform E and nu; do not silently supply per-layer elastic constants.")
        if not all(np.isfinite(layer[key]) for key in ("top_depth_m", "bottom_depth_m", "stress_pa", "toughness_pa_sqrt_m", "carter_m_sqrt_s")):
            raise ValueError("Layer parameters must be finite.")
    m = config["mesh"]
    if any(m[key] < 11 or m[key] % 2 == 0 for key in ("nx", "ny")):
        raise ValueError("Use odd mesh dimensions >=11; the injection must also align with a cell center.")
    xbounds, ybounds = center_bounds(m)
    z0 = depth_reference(config)
    if layers[0]["top_depth_m"] > z0-ybounds[1] or layers[-1]["bottom_depth_m"] < z0-ybounds[0]:
        raise ValueError("Layers must cover the numerical domain.")
    source = source_coordinates(config)
    if not (xbounds[0] < source[0] < xbounds[1] and ybounds[0] < source[1] < ybounds[1]):
        raise ValueError("Domain must enclose the requested injection point.")
    for axis, bounds, count in zip(source, (xbounds, ybounds), (m["nx"], m["ny"])):
        spacing = (bounds[1]-bounds[0])/(count-1)
        if axis-config["initial_radius_m"] <= bounds[0]-spacing/2 or axis+config["initial_radius_m"] >= bounds[1]+spacing/2:
            raise ValueError("The initial radial seed must fit inside the physical domain around the source.")
    times = np.asarray(config["snapshot_times_s"], dtype=float)
    if times.ndim != 1 or not len(times) or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("Snapshot times must be finite and strictly increasing.")
    if times[-1] > config["final_time_s"] or times[0] <= 0:
        raise ValueError("Snapshot times must be positive and not exceed final time.")
    return config


def layer_field(config: dict, key: str):
    z0 = depth_reference(config)
    def field(x: float, y: float, alpha: float = 0.0) -> float:
        depth = z0 - y
        for layer in config["layers"]:
            if layer["top_depth_m"] <= depth < layer["bottom_depth_m"]:
                return layer[key]
        # PyFrac can evaluate just beyond domain faces during front reconstruction.
        if depth < config["layers"][0]["top_depth_m"]:
            return config["layers"][0][key]
        if depth >= config["layers"][-1]["bottom_depth_m"]:
            return config["layers"][-1][key]
        raise ValueError(f"No layer covers depth {depth} m.")
    return field


def injection_metadata(config: dict, mesh, source_elements) -> dict:
    """Reject source snapping and record requested and actual physical coordinates."""
    requested = np.asarray(source_coordinates(config), dtype=float)
    elements = np.asarray(source_elements, dtype=int).reshape(-1)
    actual = np.asarray(mesh.CenterCoor[elements], dtype=float)
    if len(elements) != 1 or not np.allclose(actual[0], requested, rtol=0, atol=1e-8):
        raise ValueError("The requested injection must align exactly with one mesh cell center; source snapping is prohibited.")
    z0 = depth_reference(config)
    return {
        "depth_reference_m": z0,
        "coordinate_rule": "depth_m = depth_reference_m - PyFrac_y_m",
        "source_requested_xy_m": requested.tolist(),
        "source_actual_xy_m": actual[0].tolist(),
        "source_requested_x_m": float(requested[0]),
        "source_actual_x_m": float(actual[0, 0]),
        "source_requested_depth_m": float(config["injection_depth_m"]),
        "source_actual_depth_m": float(z0-actual[0, 1]),
        "source_element": int(elements[0]),
        "source_at_requested_coordinates": True,
    }


def measure(fr: Fracture, initial_volume: float, initial_time: float, config: dict) -> dict:
    area_cell = float(fr.mesh.EltArea)
    volume = float(np.sum(fr.w) * area_cell)
    leakoff = float(np.sum(fr.LkOffTotal))
    delta_t = float(fr.time - initial_time)
    pumped = config["injection_rate_m3_s"] * delta_t
    expected = initial_volume + pumped - leakoff
    front = np.asarray(fr.Ffront)
    xpos = front[:, [0, 2]]
    ypos = front[:, [1, 3]]
    return {
        "time_s": float(fr.time), "elapsed_from_seed_s": delta_t,
        "length_m": float(xpos.max()-xpos.min()),
        "height_m": float(ypos.max()-ypos.min()),
        "top_depth_m": float(depth_reference(config)-ypos.max()),
        "bottom_depth_m": float(depth_reference(config)-ypos.min()),
        "area_m2": float(area_cell * (len(fr.EltChannel)+np.sum(fr.FillF))),
        "volume_m3": volume, "leakoff_m3": leakoff,
        "pumped_since_seed_m3": pumped, "expected_volume_m3": expected,
        "mass_relative_error": float(abs(volume-expected)/max(initial_volume+pumped, 1e-15)),
        "max_aperture_mm": float(np.max(fr.w)*1000),
        "source_net_pressure_mpa": float(np.mean(fr.pNet[fr.source])*1e-6),
        "n_crack_cells": int(len(fr.EltCrack)),
        "n_closed_cells": int(len(fr.closed)),
        "last_step_closed_leakoff_m3": float(np.sum(fr.LkOff[np.asarray(fr.closed,dtype=int)])),
        "finite_fields": bool(np.all(np.isfinite(fr.w)) and np.all(np.isfinite(fr.pNet[fr.EltCrack]))),
        "nonnegative_aperture": bool(np.min(fr.w) >= -1e-10),
        "boundary_clear": boundary_clear(front, fr.mesh)
    }


class ExportController(Controller):
    """Keep upstream solver unchanged; export every accepted output state."""

    def __init__(self, *args, C=None, config: dict, output_dir: Path, initial_volume: float, initial_time: float):
        self.config = config
        self.output_dir = output_dir
        self.initial_volume = initial_volume
        self.initial_time = initial_time
        self.output_history = AcceptedOutputHistory(output_dir)
        self.history = self.output_history.rows
        self.states: list[Fracture] = []
        super().__init__(*args,C=C)

    def output(self, fr: Fracture) -> None:
        row = measure(fr, self.initial_volume, self.initial_time, self.config)
        if not self.output_history.append(row):
            return
        if self.output_history.last_update_was_rollback:
            self.states[:] = [state for state in self.states if state.time < fr.time-1e-9]
        self.write_history()
        guard = getattr(self, "front_state_guard", None)
        if guard is not None:
            guard.export(self.output_dir / "front_state_guard.json")
        material_adapter = getattr(self, "material_refresh_adapter", None)
        if material_adapter is not None:
            material_adapter.export(self.output_dir / "material_refresh_adapter.json")
        scheduler = getattr(self, "scheduled_time_steps", None)
        if scheduler is not None:
            scheduler.export(self.output_dir / "scheduled_time_steps.json")
        print(f"Accepted t={fr.time:.4f}s L={row['length_m']:.2f}m H={row['height_m']:.2f}m balance={row['mass_relative_error']:.3g}", flush=True)
        times = np.asarray(self.config["snapshot_times_s"])
        if np.any(np.isclose(fr.time, times, atol=1e-7, rtol=0)) or fr.time >= self.config["final_time_s"]:
            self.export_state(fr)
            self.states.append(fr)

    def write_history(self) -> None:
        with (self.output_dir / "history.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(self.history[0]))
            writer.writeheader()
            writer.writerows(self.history)

    def export_state(self, fr: Fracture, name: str | None = None) -> None:
        mesh = fr.mesh
        active = np.zeros(mesh.NumberOfElts, dtype=bool)
        active[fr.EltCrack] = True
        channel = np.zeros(mesh.NumberOfElts, dtype=bool)
        channel[fr.EltChannel] = True
        closed = np.zeros(mesh.NumberOfElts, dtype=bool)
        closed[fr.closed] = True
        fully_traversed = np.zeros(mesh.NumberOfElts, dtype=bool)
        fully_traversed[np.asarray(fr.fully_traversed,dtype=int)] = True
        fraction = np.zeros(mesh.NumberOfElts)
        fraction[fr.EltChannel] = 1.0
        fraction[fr.EltTip] = fr.FillF
        front = np.asarray(fr.Ffront).copy()
        z0 = depth_reference(self.config)
        source_info = injection_metadata(self.config, mesh, fr.source)
        front[:, [1, 3]] = z0 - front[:, [1, 3]]
        fields = {
            "time_s": float(fr.time), "nx": mesh.nx, "ny": mesh.ny,
            "hx_m": mesh.hx, "hy_m": mesh.hy,
            "x_m": mesh.CenterCoor[:, 0],
            "depth_m": z0-mesh.CenterCoor[:, 1],
            **source_info,
            "aperture_m": fr.w, "net_pressure_pa": fr.pNet,
            "fluid_pressure_pa": fr.pFluid, "active": active, "channel": channel, "closed": closed,
            "fully_traversed": fully_traversed,
            "fill_fraction": fraction, "front_segments_m": front,
            "stress_pa": self.solid_prop.SigmaO,
            "toughness_pa_sqrt_m": self.solid_prop.K1c,
            "carter_m_sqrt_s": self.solid_prop.Cprime/2,
            "solver_kprime_pa_sqrt_m": self.solid_prop.Kprime,
            "solver_kprime_from_function": bool(self.solid_prop.inv_with_heter_K1c),
            "solver_cprime_m_sqrt_s": self.solid_prop.Cprime,
        }
        geology = getattr(self, "geology_provider", None)
        if geology is not None:
            sampled = geology.vector_fields(mesh.CenterCoor[:, 0], mesh.CenterCoor[:, 1])
            # Preserve per-cell provenance at each saved state, including after a
            # material refresh. Never replace the solver's saved stress/pressure.
            for key in ("native_global_id", "native_grid_k", "baseline_donor_global_id",
                        "synthetic_extension", "synthetic_extension_side",
                        "stress_baseline_pa", "stress_residual_pa"):
                if key in sampled:
                    value = np.asarray(sampled[key])
                    if value.shape != (mesh.NumberOfElts,):
                        raise ValueError(f"Geology provenance must contain one value per cell: {key}")
                    fields[key] = value
        name = name or f"state_{fr.time:09.3f}s"
        np.savez_compressed(self.output_dir / f"{name}.npz", **fields)
        with (self.output_dir / f"{name}_front.csv").open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.writer(file)
            writer.writerow(["x1_m", "depth1_m", "x2_m", "depth2_m"])
            writer.writerows(front)


def _run_case(config_path: Path, output_dir: Path, backend_override: str | None = None) -> dict:
    config = read_config(config_path)
    backend_name = backend_override or config.get("compute_backend", "cpu")
    if backend_name not in {"cpu", "cpu_cached", "cuda"}:
        raise ValueError("compute_backend must be cpu, cpu_cached, or cuda.")
    config["compute_backend"] = backend_name
    if "geology" in config:
        for key in ("data_dir", "source_config", "field_file", "geometry_file",
                    "properties_file", "parent_file"):
            if config["geology"].get(key):
                data_dir = Path(config["geology"][key])
                if not data_dir.is_absolute():
                    data_dir = config_path.resolve().parent / data_dir
                config["geology"][key] = str(data_dir.resolve())
        extension = config["geology"].get("extension", {})
        if extension.get("parent_file"):
            parent_path = Path(extension["parent_file"])
            if not parent_path.is_absolute():
                parent_path = config_path.resolve().parent / parent_path
            extension["parent_file"] = str(parent_path.resolve())
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}. Use a new --output directory to keep runs separate.")
    output_dir.mkdir(parents=True, exist_ok=True)
    record_run_provenance(output_dir, config_path)
    (output_dir / "config.json").write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"Output directory: {output_dir}", flush=True)
    logging.basicConfig(level=logging.WARNING)
    params = config["mesh"]
    mesh = make_mesh(params)
    eprime = config["young_modulus_pa"]/(1-config["poisson_ratio"]**2)
    if "geology" in config:
        from geology_factory import load_geology

        geology = load_geology(config, config_path)
        # Cover cell faces and one extra spacing for front sampling, not just centers.
        ymin, ymax, xmin, xmax = mesh.physDomainLimits
        geology.assert_coverage(xmin-mesh.hx, xmax+mesh.hx,
                                depth_reference(config)-ymax-mesh.hy,
                                depth_reference(config)-ymin+mesh.hy)
        stress_func, k_func, carter_func = geology.stress, geology.toughness, geology.leakoff
        metadata = geology.metadata()
    else:
        stress_func, k_func, carter_func = (layer_field(config,key) for key in
                                           ("stress_pa", "toughness_pa_sqrt_m", "carter_m_sqrt_s"))
    sampling = config.get("material_sampling","callbacks")
    material_adapter = None
    if sampling == "cellwise":
        if "geology" not in config:
            raise ValueError("Cellwise material sampling requires a frozen geology provider.")
        inputs = geology.vector_fields(mesh.CenterCoor[:,0],mesh.CenterCoor[:,1])
        # All three arrays must be passed together: upstream refresh with a
        # mixed callback/array can replace heterogeneous Kprime by its first value.
        solid = MaterialProperties(mesh,eprime,toughness=inputs["toughness_pa_sqrt_m"],
            confining_stress=inputs["stress_pa"],Carters_coef=inputs["carter_m_sqrt_s"],minimum_width=1e-8)
        if not np.allclose(solid.Kprime,(32/np.pi)**0.5*inputs["toughness_pa_sqrt_m"],rtol=1e-14,atol=0):
            raise ValueError("Sampled spatial toughness was lost inside MaterialProperties.")
        from cellwise_material_adapter import install_cellwise_material_adapter
        material_adapter = install_cellwise_material_adapter(solid, geology)
        material_adapter.export(output_dir / "material_refresh_adapter.json")
    elif sampling == "callbacks":
        solid = MaterialProperties(mesh, eprime, K1c_func=k_func,
            confining_stress_func=stress_func, Carters_coef_func=carter_func, minimum_width=1e-8)
    else:
        raise ValueError(f"Unknown material_sampling: {sampling}")
    if "geology" in config:
        metadata.update(material_sampling=sampling, tip_toughness_rule=(
            "Stock local ribbon-cell Kprime array on a fixed grid. Frozen cellwise arrays are resampled after stock checkpoint material refresh. Spatial K is a discretization approximation requiring refinement."
            if sampling == "cellwise" else "Stock function-based heterogeneous tip inversion; callbacks reject any query outside archive."),
            solver_Kprime_range=[float(np.min(solid.Kprime)),float(np.max(solid.Kprime))])
        (output_dir / "geology_metadata.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding="utf-8")
    source = source_coordinates(config)
    injection = InjectionProperties(config["injection_rate_m3_s"], mesh, source_coordinates=source)
    source_info = injection_metadata(config, mesh, injection.sourceElem)
    (output_dir / "coordinate_metadata.json").write_text(json.dumps(source_info,ensure_ascii=False,indent=2),encoding="utf-8")
    fluid = FluidProperties(viscosity=config["viscosity_pa_s"])
    sim = SimulationProperties()
    sim.finalTime = config["final_time_s"]
    if config.get("strict_final_time", False):
        # The stock 0.999*finalTime condition can skip the final requested snapshot.
        sim.terminating_criterion = lambda fracture: fracture.time < sim.finalTime
    sim.set_solTimeSeries(np.asarray(config["snapshot_times_s"], dtype=float))
    sim.plotFigure = False
    sim.plotVar = []
    # output() is overridden for portable exports; this flag activates accepted-step callbacks.
    sim.saveToDisk = True
    sim.set_outputFolder(str(output_dir / "upstream"))
    sim.log2file = False
    sim.frontAdvancing = "implicit"
    sim.projMethod = "LS_continousfront"
    sim.useBlockToeplizCompression = True
    sim.EHL_iter_lin_solve = True
    sim.tmStpPrefactor = config.get("time_step_prefactor", 0.5)
    sim.enableRemeshing = False
    sim.maxTimeSteps = config.get("max_time_steps", 1000)
    init = InitializationParameters(Geometry("radial",radius=config["initial_radius_m"],center=source), regime="M")
    seed = Fracture(mesh, init, solid, fluid, injection, sim)
    elastic_matrix = None
    seed_checks = {"source_at_requested_coordinates": True,
                   "source_at_origin": bool(np.allclose(source, [0.0, 0.0], rtol=0, atol=1e-8))}
    if config.get("seed_initialization") == "elastic_equilibrated_M_width":
        # M supplies a common prescribed opening, not an uncomputed injection history.
        # Public static initialization enforces the same discrete elastic operator.
        m_seed = seed
        elastic_matrix = load_isotropic_elasticity_matrix_toepliz(mesh,eprime,C_precision=np.float64,Kernel="R0")
        keep_matvec_vector(elastic_matrix)
        static_init = InitializationParameters(
            Geometry("radial",radius=config["initial_radius_m"],center=source),
            regime="static", time=float(m_seed.time), width=m_seed.w.copy(),
            tip_velocity=m_seed.v.copy(), elasticity_matrix=elastic_matrix)
        seed = Fracture(mesh,static_init,solid,fluid,injection,sim)
        from validate_results import channel_traction_r0, relative_l2

        crack = np.asarray(seed.EltCrack,dtype=int)
        traction = channel_traction_r0(mesh,eprime,seed.w,crack,crack)
        crack_rows = np.full(mesh.NumberOfElts,-1,dtype=int)
        crack_rows[crack] = np.arange(len(crack))
        tip_rows = crack_rows[np.asarray(seed.EltTip,dtype=int)]
        if np.any(tip_rows < 0):
            raise ValueError("Initial tip cells must be members of the crack.")
        a,b = mesh.hx/2,mesh.hy/2
        diagonal = eprime/(8*np.pi)*4*np.hypot(a,b)/(a*b)
        filling = np.maximum(np.asarray(seed.FillF)-0.25,0.1)
        traction[tip_rows] += diagonal*((1-filling)/filling*np.pi/4)*seed.w[seed.EltTip]
        traction_error = relative_l2(traction,seed.pNet[crack])
        seed_checks.update({
            "opening_unchanged": bool(np.array_equal(seed.w,m_seed.w)),
            "front_unchanged": bool(np.array_equal(seed.Ffront,m_seed.Ffront)),
            "seed_time_unchanged": bool(seed.time == m_seed.time),
            "elastic_traction_relative_l2": traction_error,
            "elastic_traction_pass": bool(traction_error <= 1e-7),
            "fluid_pressure_equals_stress_plus_net": bool(np.allclose(
                seed.pFluid[crack],solid.SigmaO[crack]+seed.pNet[crack],rtol=0,atol=1e-7)),
        })
        if not all(v for k,v in seed_checks.items() if k not in {"elastic_traction_relative_l2", "source_at_origin"}):
            raise ValueError(f"Prescribed elastic seed checks failed: {seed_checks}")
    t0 = float(seed.time)
    volume0 = float(np.sum(seed.w)*mesh.EltArea)
    volume0_upstream = float(seed.FractureVolume)
    if t0 >= sim.finalTime or min(config["snapshot_times_s"]) <= t0:
        raise ValueError(f"Target times must exceed seed time {t0:.6g}s.")
    (output_dir / "seed_checks.json").write_text(json.dumps(seed_checks,ensure_ascii=False,indent=2),encoding="utf-8")
    controller = ExportController(seed, solid, fluid, injection, sim, C=elastic_matrix, config=config,
        output_dir=output_dir, initial_volume=volume0, initial_time=t0)
    controller.material_refresh_adapter = material_adapter
    if "geology" in config:
        controller.geology_provider = geology
    controller.output(seed)
    controller.export_state(seed, name="seed_state")
    guard = None
    if config.get("front_state_guard", False):
        from front_state_consistency import install_front_state_guard
        guard = install_front_state_guard()
        controller.front_state_guard = guard
        guard.export(output_dir / "front_state_guard.json")
    scheduler = None
    if config.get("enforce_scheduled_times", False):
        from scheduled_time_steps import install_scheduled_time_steps
        # Outer wrapper limits each retry before the inner guard and PDE see dt.
        scheduler = install_scheduled_time_steps(config["snapshot_times_s"], sim.finalTime)
        controller.scheduled_time_steps = scheduler
        scheduler.export(output_dir / "scheduled_time_steps.json")
    # Install locally after prescribed initialization; CPU remains the default.
    # Every attempted state and all physical/numerical tolerances stay upstream.
    ehl_cache = None
    gpu_elasticity = None
    active_index = None
    backend_setup_start = time.perf_counter()
    try:
        if backend_name in {"cpu_cached", "cuda"}:
            from ehl_operator_cache import install_ehl_operator_cache
            ehl_cache = install_ehl_operator_cache()
        if config.get("active_index_optimization", False):
            from active_index_cache import install_active_index_cache
            active_index = install_active_index_cache()
        if backend_name == "cuda":
            from gpu_elasticity import install_gpu_elasticity
            if controller.C is None:
                # Identical builder and arguments to Controller.run's fixed-grid
                # isotropic Toeplitz branch; make the instance available to wrap.
                controller.C = load_isotropic_elasticity_matrix_toepliz(
                    mesh, eprime, Kernel=sim.elasticKernel, useHMATdot=sim.useHmat)
                keep_matvec_vector(controller.C)
            gpu_elasticity = install_gpu_elasticity(
                controller.C, min_entries=config.get("gpu_min_entries", 262144))
    except BaseException as error:
        # Setup happens after the numerical guards were installed. Restore all
        # process-local patches if CUDA is unavailable, even before run starts.
        finalize_adapters(output_dir, {"name": backend_name, "setup_failed": True}, [
            ("gpu_elasticity", gpu_elasticity), ("active_index_cache", active_index),
            ("ehl_operator_cache", ehl_cache),
            ("scheduled_time_steps", scheduler), ("front_state_guard", guard),
            ("material_refresh_adapter", material_adapter)], error)
        raise
    backend_setup_wall_s = time.perf_counter() - backend_setup_start
    backend_metrics = {"name": backend_name, "setup_wall_s": backend_setup_wall_s}
    start = time.perf_counter()
    failure = None
    try:
        controller.run()
    except (Exception, SystemExit, KeyboardInterrupt) as error:
        failure = error
    finally:
        failure, adapter_reports = finalize_adapters(output_dir, backend_metrics, [
            ("gpu_elasticity", gpu_elasticity), ("active_index_cache", active_index),
            ("ehl_operator_cache", ehl_cache),
            ("scheduled_time_steps", scheduler), ("front_state_guard", guard),
            ("material_refresh_adapter", material_adapter)], failure)
    elapsed = time.perf_counter()-start
    final = controller.fracture
    controller.output(final)
    summary = {
        "config": config, "solver_commit": COMMIT, "seed_time_s": t0,
        "seed_volume_m3": volume0, "wall_time_s": elapsed,
        "seed_upstream_weighted_volume_m3": volume0_upstream,
        "successful_time_steps": int(controller.successfulTimeSteps),
        "reached_final_time": bool(np.isclose(final.time, sim.finalTime)),
        "final": measure(final, volume0, t0, config),
        "max_mass_relative_error": max(row["mass_relative_error"] for row in controller.history),
        "seed_note": "M radial seed; reported injection/balance measured from this seed, not t=0.",
        "volume_note": "Cell-averaged tip width: V=sum(w)*cell_area. FillF is used only for geometric area.",
        "initialization": ("Common M opening followed by public static elastic initialization; tip-corrected Cw sets pNet and pFluid=stress+pNet. Initial pressure gradients are a prescribed-seed transient, not a simulated prior injection history."
                           if elastic_matrix is not None else "Prescribed M radial seed; initial fluid pressure includes local closure stress. This is not a simulated heterogeneous injection history before the seed."),
        "seed_checks": seed_checks, "coordinates": source_info,
        "compatibility_adapter": COMPATIBILITY_NOTE if elastic_matrix is not None else None,
        "strict_final_time": bool(config.get("strict_final_time", False)),
        "compute_backend": backend_metrics,
        "output_history": controller.output_history.report(),
        "front_state_guard": adapter_reports["front_state_guard"],
        "material_refresh_adapter": adapter_reports["material_refresh_adapter"],
        "scheduled_time_steps": adapter_reports["scheduled_time_steps"],
        "failure": None if failure is None else {"type": type(failure).__name__, "message": str(failure)},
    }
    (output_dir / "summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    (output_dir / "config.json").write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding="utf-8")
    controller.write_history()
    if not summary["reached_final_time"]:
        controller.export_state(final, name="last_accepted_state")
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    if failure is not None:
        raise failure
    if not summary["reached_final_time"]:
        raise RuntimeError(f"Solver stopped at {final.time}s before requested time {sim.finalTime}s.")
    return summary


def run_case(config_path: Path, output_dir: Path, backend: str | None = None) -> dict:
    """Preserve initialization and solver failures without overwriting old runs."""
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    try:
        if backend is None:
            return _run_case(config_path,output_dir)
        return _run_case(config_path,output_dir,backend_override=backend)
    except (Exception, SystemExit, KeyboardInterrupt) as error:
        if output_dir.is_dir():
            failure = {"type":type(error).__name__,"message":str(error),
                       "traceback":traceback.format_exc(),"solver_commit":COMMIT,
                       "status":"failed; retained evidence is not an accepted simulation result"}
            (output_dir / "failure.json").write_text(json.dumps(failure,ensure_ascii=False,indent=2),encoding="utf-8")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"configs"/"layered.json")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--backend", choices=("cpu", "cpu_cached", "cuda"), default=None,
                        help="Override the configured compute backend; cpu preserves the original path.")
    args = parser.parse_args()
    output = args.output or ROOT/"results"/(args.config.stem+"_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run_case(args.config,output.resolve(),backend=args.backend)
