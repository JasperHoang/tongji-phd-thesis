"""Frozen v11 composite plus a declared deeper native retry policy.

All v11 PDE and front/contact dependency files are byte-identical copies. Only
the public Controller retry controls are set before its unchanged method runs.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys


IMPLEMENTED_MODES = ("implicit_incremental_contact_supply_ordered_ssd_v15",)
SOURCE_DEPENDENCIES = (
    "assembly_consistency.py", "numerical_guards.py", "pressure_supply.py", "accepted_guard.py",
    "retry_settings.py", "correct_fmm.py", "evidence_spool.py", "upstream_v11/repairs.py", "upstream_v11/base_repairs.py",
    "upstream_v11/front_adapter.py", "upstream_v11/pressure_observer.py",
    "upstream_v11/stable_area.py", "upstream_v11/stable_area_implicit.py",
    "upstream_v11/balanced_time_steps.py", "upstream_v11/contact_traction.py",
    "upstream_v11/implicit_front_adapter.py", "upstream_v11/incremental_front_contract.py",
    "upstream_v11/incremental_edge_front.py",
)


def load(relative: str, name: str):
    path = Path(__file__).parent / relative
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class Composite:
    def __init__(self, output: Path, pressure_model="active_pore_floor"):
        self.pressure_model = pressure_model
        self.spool = load("evidence_spool.py", "coal_diagnostic_spool").EvidenceSpool(output)
        self.output = self.spool.stage
        self.native = self.retry = self.assembly = self.guards = self.supply = self.supply_solve = self.accepted = self.fmm = None

    def install(self):
        self.output.mkdir(parents=True, exist_ok=True)
        self.assembly = load("assembly_consistency.py", "coal_recovery_assembly").AssemblyConsistency(self.output / "consistent_carter").install()
        self.fmm = load("correct_fmm.py", "coal_ordered_fmm").OrderedFMM(self.output / "ordered_fmm").install()
        self.supply = load("pressure_supply.py", "coal_pressure_supply").PressureSupply(self.output / "pressure_supply")
        self.supply.model_name = self.pressure_model
        self.supply.defer_absolute_pressure_guard_to_attempt = getattr(self, "defer_absolute_pressure_guard_to_attempt", False)
        self.supply.install()
        original = load("upstream_v11/repairs.py", "coal_deep_retry_original_v11")
        self.native = original.install_repair("implicit_incremental_contact", self.output)
        self.supply_solve = self.supply.install_solve()
        self.guards = load("numerical_guards.py", "coal_recovery_guards").NumericalGuards(self.output / "numerical_guards").install()
        if self.supply.defer_absolute_pressure_guard_to_attempt:
            self.guards.minimum_pressure_pa = 1.0
        controls = load("retry_settings.py", "coal_deep_retry_public_settings")
        self.retry = controls.RetrySettings(self.output)
        # Keep this parent-relative native report inside this case's unique
        # spool, preventing different SSD cases from sharing its filename.
        self.retry.report_path = self.output / 'actual_retry_settings.json'
        self.retry.install()
        self.accepted = load("accepted_guard.py", "coal_accepted_supply_guard").AcceptedSupplyGuard(self.supply, self.output / "accepted_supply_guard").install()
        (self.output / "deep_retry_composition.json").write_text(json.dumps({
            "numerical_variant": "B106_layer_Carter_"+self.pressure_model+"_from_coal_v15",
            "derived_from": "coal implicit_supply_ordered_ssd_v15",
            "pressure_boundary": ("Bounded outward flux: L=0 permits pf<pi; 0<L<LC fixes pf=pi+1Pa; L=LC permits pf>pi. Absolute 1Pa safeguard retained." if self.pressure_model=="bounded_outflow_valve" else "Layer pi+1Pa for positive Carter potential, 1Pa safeguard for zero-potential/impermeable cells"),
            "mode": IMPLEMENTED_MODES[0], "front_scheme": "implicit",
            "maxReattempts": 24, "reAttemptFactor": .8,
            "upstream_v11_dependency_files_byte_identical": False, "local_partial_tip_minimum_fork": True,
            "active_contact_Carter_mass_source_retained": True,
            "FMM_interpolation_support_added_center_rings": 1,
            "causal_domain_local_ordered_FMM": True,
            "diagnostic_IO_spooled_to_SSD": True,
            "negative_absolute_pressure_candidates_rejected": True,
            "absolute_pressure_check_at_completed_attempt_only": self.supply.defer_absolute_pressure_guard_to_attempt,
            "native_advance_time_step_body_changed": False,
            "PDE_and_contact_tolerances_changed": True, "change_scope": "same-footprint whole-cell residual width = asperity aperture times old FillF; no pressure/release threshold change",
            "stock_rollback_counter_changed": False,
            "physics_changed": True, "layer_Carter_coefficients_changed": False,
            "pressure_leakoff_complementarity_added": True,
            "user_authorized_supply_and_pressure_constraints": True,
            "pde_validated": False,
        }, indent=2), encoding="utf-8")
        return self

    def uninstall(self):
        errors = []
        for name in ("accepted", "retry", "guards", "supply_solve", "native", "supply", "fmm", "assembly"):
            component = getattr(self, name)
            if component is not None:
                try:
                    component.uninstall()
                    setattr(self, name, None)
                except Exception as error:
                    errors.append(error)
        try:
            self.spool.sync()
            import shutil
            source = self.spool.final/'actual_retry_settings.json'
            if source.is_file():
                target = self.spool.final.parent/'actual_retry_settings.json'
                shutil.copyfile(source,target)
                if source.read_bytes()!=target.read_bytes():
                    raise RuntimeError('Case-root retry report mirror mismatch')
        except Exception as error:
            errors.append(error)
        if errors:
            import traceback
            (self.spool.final/'ssd_cleanup_errors.json').write_text(json.dumps([
                {'type':type(error).__name__,'message':str(error),'traceback':''.join(traceback.format_exception(error))}
                for error in errors],ensure_ascii=False,indent=2),encoding='utf-8')
            raise ExceptionGroup('Uninstall or SSD mirror failure; SSD evidence retained',errors)


def install_repair(mode: str, output_dir: Path):
    if mode not in IMPLEMENTED_MODES:
        raise ValueError(f"Unsupported mode {mode}")
    adapter = Composite(output_dir)
    try:
        return adapter.install()
    except BaseException as error:
        try:
            adapter.uninstall()
        except BaseException as cleanup:
            error.add_note(f"Retry composite cleanup failed: {type(cleanup).__name__}: {cleanup}")
        raise
