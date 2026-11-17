"""Bounded, read-only evidence from the *actual* installed EHL assembly.

Install after numerical/cache adapters and uninstall before them. This observer
does not call the solver again, rebuild conductivity from the returned aperture,
alter a return object, clip pressure or change any acceptance criterion.
"""
from __future__ import annotations

from collections import Counter
from functools import wraps
import importlib
import inspect
import json
from pathlib import Path
import sys
from typing import Callable

import numpy as np
from scipy import sparse


def _json(value):
    if isinstance(value, np.ndarray):
        return _json(value.tolist())
    if isinstance(value, np.generic):
        return _json(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_json(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json(item) for key, item in value.items()}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return {"type": type(value).__module__ + "." + type(value).__name__}


def _range(value) -> dict:
    a = np.asarray(value)
    finite = a[np.isfinite(a)]
    return {"size": a.size, "nonfinite": a.size-finite.size,
            "min": float(finite.min()) if finite.size else None,
            "max": float(finite.max()) if finite.size else None,
            "max_abs": float(np.abs(finite).max()) if finite.size else None}


def _bind(function: Callable, args: tuple, kwargs: dict) -> dict:
    return inspect.signature(function).bind(*args, **kwargs).arguments


def _r0_rows(C, rows, columns, width):
    """Independent row-wise R0 arithmetic; never changes operator domains/cache.

    This is a diagnostic recomputation of Cw, not a second solve. Only a row at a
    time is materialized. HMAT/preconditioning/other kernels are not represented.
    """
    if (getattr(C, "kerneltype", None) != "Isotropic_R0"
            or getattr(C, "useHMATdot", False)
            or getattr(C, "left_precJ", False) or getattr(C, "right_precJ", False)):
        return None
    nx = C.nx
    coe = np.asarray(C.C_toeplitz_coe)
    columns = np.asarray(columns, dtype=np.int64)
    col_y, col_x = np.divmod(columns, nx)
    values = []
    for cell in rows:
        iy, ix = divmod(int(cell), nx)
        row = coe[np.abs(col_x-ix)+nx*np.abs(col_y-iy)]
        value = float(np.dot(row, width[columns]))
        if getattr(C, "enable_tip_corr", False) and cell in C.EltTip:
            if cell in columns:
                value += float(C.tipcorr[cell]*width[cell])
        values.append(value)
    return np.asarray(values)


def mass_residual(capture: dict, final_w, final_p) -> dict:
    """Residual in metres using the last matrix that the solver really built.

    R = dw + cf*wHalf*dp - dt*F_last*p - dt*G - dt*Q/area + L/area.
    Stock active-contact equations explicitly omit leak-off there. A ghost
    pressure of zero matches stock block extraction (the ghost column is unused).
    No division by a tiny norm is used as a solver acceptance rule.
    """
    args = capture["args"]
    ids, active = np.asarray(args[0], int), np.asarray(args[15], int)
    frac, fluid, dt = args[5], args[6], float(args[9])
    matrix = capture["matrix"]
    pressure = np.zeros(matrix.shape[1], dtype=float)
    pressure[:len(ids)] = np.asarray(final_p)[ids]
    flow = dt*np.asarray(matrix.dot(pressure)).reshape(-1)
    delta = np.asarray(final_w)[ids]-capture["old_w"][ids]
    comp = (fluid.compressibility*capture["w_half"][ids]
            *(np.asarray(final_p)[ids]-capture["old_p"][ids]))
    gravity = dt*capture["gravity"][ids]
    injection = dt*np.asarray(args[10])[ids]/frac.mesh.EltArea
    leak = np.array(np.asarray(args[14])[ids]/frac.mesh.EltArea, copy=True)
    leak[np.isin(ids, active)] = 0.0
    residual = delta+comp-flow-gravity-injection+leak
    scale = np.abs(delta)+np.abs(comp)+np.abs(flow)+np.abs(gravity)+np.abs(injection)+np.abs(leak)
    relative = np.divide(np.abs(residual), scale, out=np.full_like(scale, np.nan), where=scale > 0)
    return {"global_ids": ids, "residual_m": residual, "term_scale_m": scale,
            "relative_residual": relative, "delta_w_m": delta,
            "compressibility_m": comp, "dt_flux_m": flow, "dt_gravity_m": gravity,
            "dt_injection_m": injection, "leakoff_m": leak}


class PressureObserver:
    """Keep lightweight EHL summaries and at most first 3 + latest full events."""

    def __init__(self, output_dir: Path, *, modules=None):
        self.output = Path(output_dir)
        self.output.mkdir(parents=True, exist_ok=False)
        self.counts = Counter()
        self.errors = []
        self.context = None
        self.hooks = []
        self.installed = False
        if modules is None:
            modules = {key: importlib.import_module(name) for key, name in {
                "ehl": "pyfrac.systems.sol_sys_EHL",
                "dispatcher": "pyfrac.systems.sol_sys_dispatcher",
                "assembly": "pyfrac.systems.make_sys_back_subst_EHL",
                "tip": "pyfrac.tip.tip_inversion"}.items()}
        self.modules = modules
        try:
            self._install()
        except BaseException:
            for obj, name, old, replacement in reversed(self.hooks):
                if getattr(obj, name) is replacement:
                    setattr(obj, name, old)
            self.installed = False
            raise

    def _safe(self, stage, action):
        try:
            return action()
        except Exception as error:
            self.counts["observation_errors"] += 1
            record = {"stage": stage, "exception": type(error).__name__, "message": str(error)}
            if len(self.errors) < 20:
                self.errors.append(record)
            return None

    def _write(self, path: Path, value) -> None:
        path.write_text(json.dumps(_json(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    def _append(self, name: str, value) -> None:
        with (self.output/name).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(_json(value), ensure_ascii=False, allow_nan=False)+"\n")

    def _hook(self, obj, name, replacement):
        self.hooks.append((obj, name, getattr(obj, name), replacement))
        setattr(obj, name, replacement)

    def _install(self):
        obs = self
        assembly = self.modules["assembly"]
        original_fd = assembly.get_finite_difference_matrix

        @wraps(original_fd)
        def finite_difference(*args, **kwargs):
            result = original_fd(*args, **kwargs)
            if obs.context is not None:
                obs._safe("actual_fd", lambda: obs._capture_fd(original_fd, args, kwargs, result))
            return result

        self._hook(assembly, "get_finite_difference_matrix", finite_difference)
        original_gravity = assembly.Gravity_term

        @wraps(original_gravity)
        def gravity(*args, **kwargs):
            result = original_gravity(*args, **kwargs)
            if obs.context is not None and obs.context.get("latest") is not None:
                obs._safe("actual_gravity", lambda: obs.context["latest"].update(gravity=np.array(result, copy=True)))
            return result

        self._hook(assembly, "Gravity_term", gravity)
        parent = self.modules["ehl"].EHL_sys_obj

        class ObservedEHL(parent):
            pressure_observer = obs

        for method in ("_getsys", "_getsys_simplif", "_update_sys"):
            original = getattr(parent, method)

            def make_method(original, name):
                @wraps(original)
                def observed(instance, *args, **kwargs):
                    result = original(instance, *args, **kwargs)
                    if obs.context is not None:
                        obs._safe("assembled_operator", lambda: obs._assembled(instance, name, result))
                    return result
                return observed
            setattr(ObservedEHL, method, make_method(original, method))
        self._hook(self.modules["ehl"], "EHL_sys_obj", ObservedEHL)

        # Both installed aliases are wrapped independently: they may already be
        # wrappers from a repair adapter. Neither is replaced by a stock import.
        for mod in (self.modules["ehl"], self.modules["dispatcher"]):
            original = mod.sol_sys_EHL

            def make_ehl(original):
                @wraps(original)
                def observed(*args, **kwargs):
                    # Aliases may invoke one another. The outermost call owns evidence.
                    if obs.context is not None:
                        return original(*args, **kwargs)
                    obs.counts["ehl_calls"] += 1
                    obs.context = {"call": obs.counts["ehl_calls"], "latest": None,
                                   "assemblies": 0, "system_updates": 0}
                    bound = obs._safe("ehl_arguments", lambda: _bind(original, args, kwargs))
                    if bound is not None:
                        obs.context["bound"] = bound
                    try:
                        result = original(*args, **kwargs)
                        obs._safe("final_ehl", lambda: obs._finish(result))
                        return result
                    except BaseException as error:
                        obs._safe("ehl_exception", lambda: obs._exception(error))
                        raise
                    finally:
                        obs.context = None
                return observed
            self._hook(mod, "sol_sys_EHL", make_ehl(original))

        original_brent = self.modules["tip"].brentq

        @wraps(original_brent)
        def brent(*args, **kwargs):
            try:
                return original_brent(*args, **kwargs)
            except BaseException as error:
                # The actual TipAsymInversion frame includes the global ribbon IDs.
                frame = sys._getframe(1)
                try:
                    obs._safe("tip_brent_failure", lambda: obs._brent_failure(args, kwargs, error, frame.f_locals))
                finally:
                    del frame
                raise
        self._hook(self.modules["tip"], "brentq", brent)
        self.installed = True
        self._write(self.output/"installation.json", self.report())

    def _capture_fd(self, function, callargs, kwargs, result):
        bound = _bind(function, callargs, kwargs)
        w = np.array(bound["wNplusOne"], copy=True)
        inter = bound["interItr"]
        latest = {"w_actual_assembly": w, "matrix": result.copy(),
                  "fd_row_ids": np.array(bound["EltCrack"], copy=True),
                  "assembly_solk": np.array(bound["sol"], copy=True),
                  "below_wc_previous_local": np.array(inter[1], copy=True),
                  "neiInCrack": np.array(bound["neiInCrack"], copy=True)}
        self.context["latest"] = latest
        self.context["assemblies"] += 1
        self.counts["fd_assemblies"] += 1

    def _assembled(self, instance, method, result):
        cap = self.context["latest"]
        if cap is None:
            raise RuntimeError("Installed operator did not invoke observed finite-difference alias")
        args = instance.args
        inter = result[1] if method == "_update_sys" else result[2]
        rhs = result[0] if method == "_update_sys" else result[1]
        cap.update(args=args, old_w=np.array(args[5].w, copy=True), old_p=np.array(args[5].pFluid, copy=True),
                   w_half=np.array(instance.wcNplusHalf, copy=True), matrix=instance.FinDiffOprtr.copy(),
                   rhs=np.array(rhs, copy=True), below_wc_cumulative_local=np.array(inter[1], copy=True),
                   assembly_method=method)
        if not np.array_equal(cap["fd_row_ids"], args[0]):
            raise ValueError("FD row mapping changed before operator completion")
        cap["below_wc_cumulative_global"] = np.asarray(args[1])[cap["below_wc_cumulative_local"].astype(int)]
        self.context["system_updates"] += 1
        self.counts["system_updates"] += 1

    def _finish(self, result):
        ctx, cap = self.context, self.context["latest"]
        row = {"call": ctx["call"], "fd_assemblies": ctx["assemblies"],
               "system_updates": ctx["system_updates"], "matrix_origin": "actual last installed EHL assembly"}
        if cap is None or "args" not in cap:
            row["unavailable"] = "No completed observed pressure-substitution operator"
            self._append("ehl_summary.jsonl", row)
            return
        args = cap["args"]
        w, p, data = result
        if np.ndim(w) != 1 or np.ndim(p) != 1:
            row["non_array_solver_return"] = True
            self._capture_event("non_array_return", row, cap)
            self._append("ehl_summary.jsonl", row)
            return
        cap["final_w"], cap["final_p"] = np.array(w, copy=True), np.array(p, copy=True)
        cap["final_closed"] = np.asarray(data[1], dtype=int).copy()
        residual = mass_residual(cap, w, p)
        cap["mass"] = residual
        ids = np.asarray(args[0], int)
        difference = w-cap["w_actual_assembly"]
        relative_diff = np.linalg.norm(difference[ids])/max(np.linalg.norm(w[ids]), np.finfo(float).tiny)
        pnet = p[ids]-np.asarray(args[7].SigmaO)[ids]
        extreme_local = np.argsort(np.abs(pnet))[-min(4, len(ids)):]
        rows = np.unique(np.concatenate((ids[extreme_local], cap["final_closed"])))
        cw = _r0_rows(args[11], rows, ids, np.asarray(w))
        cap["pressure_probe_ids"] = rows
        cap["pressure_probe_Cw"] = cw if cw is not None else np.asarray([])
        row.update(old_time_s=float(args[5].time), dt_s=float(args[9]),
                   new_time_s=float(args[5].time+args[9]),
                   actual_assembly_method=cap["assembly_method"],
                   actual_matrix_shape=cap["matrix"].shape,
                   old_closed_ids=np.asarray(args[5].closed), final_closed_ids=cap["final_closed"],
                   final_vs_actual_assembly_relative_l2=relative_diff,
                   final_vs_actual_assembly_max_abs_m=float(np.max(np.abs(difference[ids]))),
                   below_wc_cumulative_global=cap["below_wc_cumulative_global"],
                   mass_residual_m=_range(residual["residual_m"]),
                   mass_relative_residual=_range(residual["relative_residual"]),
                   mass_term_scale_m=_range(residual["term_scale_m"]), pnet_pa=_range(pnet),
                   actual_rhs_m=_range(cap["rhs"]),
                   mass_term_ranges_m={name: _range(residual[name]) for name in
                       ("delta_w_m", "compressibility_m", "dt_flux_m", "dt_gravity_m", "dt_injection_m", "leakoff_m")},
                   residual_scope="pressure-substitution flow balance using last actual matrix; no rebuild at final aperture",
                   residual_boundary_supported=args[12] is None,
                   Cw_diagnostic="Pure NumPy R0 rows from live coefficients; not solver _matvec; absent for unsupported kernel",
                   pressure_probe_ids=rows, pressure_probe_Cw_pa=cw,
                   pressure_probe_pFluid_pa=np.asarray(p)[rows], pressure_probe_sigma_pa=np.asarray(args[7].SigmaO)[rows],
                   pressure_probe_w_m=np.asarray(w)[rows], pressure_probe_wHist_m=np.asarray(args[5].wHist)[rows],
                   wc_m=args[7].wc, acceptance_changed=False)
        # These triggers ONLY control evidence retention, never the solver or QC.
        reasons = []
        if relative_diff > 1e-6:
            reasons.append("assembled_width_differs_from_final")
        if np.any(~np.isfinite(w[ids])) or np.any(~np.isfinite(pnet)):
            reasons.append("nonfinite")
        if np.any(np.abs(pnet) > 1e10):
            reasons.append("extreme_pressure_capture_only")
        if cap["final_closed"].size:
            reasons.append("contact_active")
        if reasons:
            self._capture_event(";".join(reasons), row, cap)
        # Keep a single latest successful EHL for a later guard rejection.
        self.last_capture = cap
        self.last_summary = row
        self._append("ehl_summary.jsonl", row)

    def _exception(self, error):
        row = {"call": self.context["call"], "exception": type(error).__name__, "message": str(error)}
        cap = self.context["latest"]
        if cap is not None and "args" in cap:
            self._capture_event("solver_exception", row, cap)
            self.last_capture, self.last_summary = cap, row
        self._append("ehl_summary.jsonl", row)

    def _capture_event(self, reason, row, cap):
        self.counts["full_events"] += 1
        destinations = [self.output/"latest_event"]
        if self.counts["full_events"] <= 3:
            destinations.append(self.output/f"event_{self.counts['full_events']:03d}")
        args = cap["args"]
        arrays = {key: value for key, value in cap.items() if isinstance(value, np.ndarray)}
        arrays.update({"global_ids": np.asarray(args[0]), "to_solve": np.asarray(args[1]),
                       "to_impose": np.asarray(args[2]), "imposed_val": np.asarray(args[3]),
                       "wc_to_impose": np.asarray(args[4]), "active": np.asarray(args[15]),
                       "old_wHist": np.asarray(args[5].wHist), "old_closed": np.asarray(args[5].closed),
                       "sigma_pa": np.asarray(args[7].SigmaO), "in_crack": np.asarray(args[13]),
                       "Q": np.asarray(args[10]), "leakoff": np.asarray(args[14]),
                       "wc": np.asarray(args[7].wc), "dt": np.asarray(args[9]),
                       "cell_area": np.asarray(args[5].mesh.EltArea),
                       "fluid_compressibility": np.asarray(args[6].compressibility)})
        arrays.update({"mass_"+key: value for key, value in cap.get("mass", {}).items()})
        C = args[11]
        for key in ("C_toeplitz_coe", "tipcorr", "EltTip", "FillFrac", "nx", "diag_val"):
            value = getattr(C, key, None)
            if value is not None:
                arrays["elasticity_"+key] = np.asarray(value)
        for directory in destinations:
            directory.mkdir(exist_ok=True)
            np.savez_compressed(directory/"state.npz", **arrays)
            sparse.save_npz(directory/"actual_FinDiffOprtr.npz", sparse.csr_matrix(cap["matrix"]))
            self._write(directory/"event.json", {"reason": reason, "summary": row,
                        "origin": "captured actual last solver assembly, never reconstructed from final w",
                        "fluid": vars(args[6]), "material_scalar_fields": {k: v for k, v in vars(args[7]).items() if np.isscalar(v)},
                        "physics_residual_supported": args[12] is None,
                        "note": "m residual, contact rows have stock zero leakoff; no new acceptance threshold"})

    def _brent_failure(self, args, kwargs, error, locals_):
        self.counts["brent_failures"] += 1
        function = args[0] if args else kwargs["f"]
        a = args[1] if len(args) > 1 else kwargs["a"]
        b = args[2] if len(args) > 2 else kwargs["b"]
        residual_args = args[3] if len(args) > 3 else kwargs.get("args", ())
        if not isinstance(residual_args, tuple):
            residual_args = (residual_args,)
        endpoints = []
        for endpoint in (a, b):
            try:
                endpoints.append({"value": function(endpoint, *residual_args)})
            except Exception as evaluation_error:
                endpoints.append({"error": type(evaluation_error).__name__, "message": str(evaluation_error)})
        frac, moving, i = locals_.get("frac"), locals_.get("moving"), locals_.get("i")
        ribbon = np.asarray(frac.EltRibbon) if frac is not None else np.asarray([], dtype=int)
        global_id = int(ribbon[moving[i]]) if moving is not None and i is not None else None
        row = {"failure": self.counts["brent_failures"], "function": function.__module__+"."+function.__name__,
               "a": a, "b": b, "residual_args": residual_args, "endpoint_residuals": endpoints,
               "exception": type(error).__name__, "message": str(error), "global_ribbon_id": global_id,
               "all_global_ribbon_ids": ribbon, "moving_local_ids": moving,
               "moving_iteration": i, "time_s": getattr(frac, "time", None), "dt": locals_.get("dt"),
               "all_a": locals_.get("a"), "all_b": locals_.get("b"),
               "residual_object_scalar_properties": [
                   {key: value for key, value in vars(item).items() if np.isscalar(value)}
                   if hasattr(item, "__dict__") else None for item in residual_args],
               "note": "Endpoints re-evaluated only after original brent failure; original exception re-raised unchanged"}
        self._append("brent_failures.jsonl", row)
        self._write(self.output/"latest_brent_failure.json", row)

    def report(self) -> dict:
        return {"schema_version": 1, "installed": self.installed, "counts": dict(self.counts),
                "errors": self.errors, "observational_only": True,
                "full_retention": "first three events plus latest event; transient last assembly only",
                "matrix_scope": "installed pressure-substitution EHL object; no monolithic fallback matrix is claimed",
                "hooks": [{"object": getattr(obj, "__name__", str(type(obj))), "attribute": name,
                           "prior_module": getattr(old, "__module__", None),
                           "prior_name": getattr(old, "__qualname__", None)} for obj, name, old, _ in self.hooks]}

    def uninstall(self) -> None:
        if not self.installed:
            return
        for obj, name, _, replacement in self.hooks:
            if getattr(obj, name) is not replacement:
                raise RuntimeError(f"Another adapter replaced {name}; refusing to overwrite it")
        # Persist last EHL even if no capture trigger fired, so a subsequent guard
        # failure can be paired with the immediately preceding actual EHL matrix.
        if hasattr(self, "last_capture"):
            self._safe("last_ehl", lambda: self._capture_event("last_ehl_before_uninstall", self.last_summary, self.last_capture))
        for obj, name, old, _ in reversed(self.hooks):
            setattr(obj, name, old)
        self.installed = False
        self._write(self.output/"observer_report.json", self.report())


def install_pressure_observer(output_dir: Path) -> PressureObserver:
    return PressureObserver(Path(output_dir))
