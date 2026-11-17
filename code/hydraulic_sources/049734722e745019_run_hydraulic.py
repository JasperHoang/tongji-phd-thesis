"""Isolated B106 120-s runner with inherited coal safeguards and exact history."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["NUMBA_CACHE_DIR"] = str(ROOT / "runtime_cache/numba")
sys.path.insert(0, str(ROOT / "code/single_fracture"))
sys.path.insert(0, str(ROOT / "code"))

import dill
import numpy as np
import run as native
from actual_attempt_limit import ActualAttemptLimit
from b106_geology import B106Geology
from b106_extended_geology import ExtendedB106Geology
from numerics_v15.repairs import Composite


def sha_array(value):
    return hashlib.sha256(np.asarray(value).tobytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), "utf-8")
    temp.replace(path)


def install_layer_carter():
    original_fields, original_metadata = B106Geology.vector_fields, B106Geology.metadata
    extended_fields, extended_metadata = ExtendedB106Geology.vector_fields, ExtendedB106Geology.metadata

    def augment(self, values):
        if not hasattr(self, "campaign_carter"):
            path = Path(self.settings["carter_layer_file"])
            if hashlib.sha256(path.read_bytes()).hexdigest() != self.settings["carter_layer_sha256"]:
                raise ValueError("Layer Carter input fingerprint changed")
            rows = list(csv.DictReader(path.open(encoding="utf-8-sig", newline="")))
            table = {int(r["K"]): r for r in rows}
            if set(table) != set(range(1, 136)) or len(rows) != 135:
                raise ValueError("Expected 135 unique native layers")
            self.campaign_carter = np.array([np.nan] + [float(table[k]["C_L_m_sqrt_s"]) for k in range(1, 136)])
            self.campaign_pi = np.array([np.nan] + [float(table[k]["p_i_MPa"])*1e6 for k in range(1, 136)])
            md = np.array([.5*(float(table[k]["top_MD_m"])+float(table[k]["bot_MD_m"])) for k in range(1,136)])
            self.campaign_pi_gradient = float(np.dot(md,self.campaign_pi[1:])/np.dot(md,md))
        layer = np.asarray(values["native_grid_k"], dtype=int)
        synthetic = np.asarray(values.get("synthetic_extension", np.zeros(layer.shape,dtype=bool)))
        if np.any(synthetic):
            side = np.asarray(values["synthetic_extension_side"])
            layer = np.where(synthetic,np.where(side<0,1,135),layer)
        if np.any((layer < 1) | (layer > 135)):
            raise ValueError("Unmapped layer")
        values["carter_m_sqrt_s"] = self.campaign_carter[layer] * float(self.settings["carter_multiplier"])
        values["reservoir_pressure_pa"] = self.campaign_pi[layer]
        if np.any(synthetic):
            values["reservoir_pressure_pa"] = np.where(synthetic,
                self.campaign_pi_gradient*(1818.+143.38/143.31*values["depth_m"]),values["reservoir_pressure_pa"])
        values["carter_donor_k"] = layer
        return values

    def fields(self,x,y):
        return augment(self,original_fields(self,x,y))

    def extended(self,x,y):
        return augment(self,extended_fields(self,x,y))

    def metadata(self):
        result = original_metadata(self)
        result.pop("uniform_carter_m_sqrt_s", None)
        result["layer_Carter"] = {key: self.settings[key] for key in ("carter_layer_file", "carter_layer_sha256", "carter_multiplier")}
        result["scope"] = "Uncalibrated layered Carter study with native B106 stress and fixed synthetic residual."
        return result

    B106Geology.vector_fields, B106Geology.metadata = fields, metadata
    ExtendedB106Geology.vector_fields = extended
    def extension_info(self):
        result=extended_metadata(self)
        result["scope"]="Uncalibrated B106 layered Carter study. Synthetic vertical additions hold terminal K1/K135 Carter coefficient and continue the declared pore-pressure gradient; report separately."
        result["Carter_extension_policy"]="Terminal donor CL hold; no new observed layer inferred."
        return result
    ExtendedB106Geology.metadata=extension_info


def install_history():
    original_output = native.ExportController.output
    original_run = native.ExportController.run

    def output(controller, fr):
        original_output(controller, fr)
        folder = controller.output_dir / "accepted_history"
        folder.mkdir(exist_ok=True)
        rows = getattr(controller, "campaign_history", [])
        if not rows:
            frozen = controller.output_dir / "source_snapshot/campaign"
            source_rows = []
            for source in (ROOT / "code").rglob("*.py"):
                relative = source.relative_to(ROOT / "code")
                target = frozen / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                source_rows.append({"file": str(relative), "sha256": hashlib.sha256(target.read_bytes()).hexdigest()})
            write_json(controller.output_dir / "campaign_code_manifest.json", source_rows)
        key = (round(float(fr.time), 9), sha_array(fr.w), sha_array(fr.pFluid))
        if rows and rows[-1]["state_key"] == list(key):
            return
        prior=next((r for r in rows if r["state_key"]==list(key)),None)
        if prior is not None:
            # A rollback can output an earlier certified state whose EHL cache
            # has expired. Reuse that exact saved state, never a later branch.
            rows=[r for r in rows if r["time_s"]<float(fr.time)-1e-9]+[prior]
            controller.campaign_history=rows
            write_json(folder/"index.json",{"accepted_branch_only":True,"steps":rows})
            return
        rows = [r for r in rows if r["time_s"] < float(fr.time)-1e-9]
        mesh = fr.mesh
        fields = controller.geology_provider.vector_fields(mesh.CenterCoor[:, 0], mesh.CenterCoor[:, 1])
        if not np.array_equal(controller.solid_prop.Cprime, 2*fields["carter_m_sqrt_s"]):
            raise RuntimeError("Layer Carter field lost during refresh/rollback")
        if not np.array_equal(controller.solid_prop.SigmaO, fields["stress_pa"]):
            raise RuntimeError("Frozen stress field lost during refresh/rollback")
        frac = np.zeros(mesh.NumberOfElts)
        frac[fr.EltChannel] = 1.
        frac[fr.EltTip] = fr.FillF
        arrays = dict(time_s=float(fr.time), width_m=np.array(fr.w), pressure_pa=np.array(fr.pFluid),
                      active=np.array(fr.EltCrack), channel=np.array(fr.EltChannel), closed=np.array(fr.closed),
                      fill_fraction=frac, arrival_s=np.array(fr.Tarrival),
                      cumulative_leakoff_m3=np.array(fr.LkOffTotal), x_m=mesh.CenterCoor[:, 0],
                      y_m=mesh.CenterCoor[:, 1], depth_m=controller.config["mesh"]["depth_reference_m"]-mesh.CenterCoor[:, 1],
                      hx_m=mesh.hx, hy_m=mesh.hy, nx=mesh.nx, ny=mesh.ny,
                      source_ids=np.array(fr.source), native_grid_k=fields["native_grid_k"],
                      reservoir_pressure_pa=fields["reservoir_pressure_pa"], stress_pa=controller.solid_prop.SigmaO,
                      carter_m_sqrt_s=fields["carter_m_sqrt_s"])
        row = {"time_s": float(fr.time), "state_key": list(key)}
        if abs(float(fr.time)-controller.initial_time) > 1e-10:
            payload = controller.campaign_numerics.supply.transport_payloads.get(key)
            if payload is None:
                raise RuntimeError("No exact EHL flux evidence for accepted transport step")
            F = payload["F"]
            ids = payload["ids"]
            wet=getattr(controller.campaign_numerics,"wet_candidate",None)
            if wet is not None:
                capture=wet.assemblies.get(wet.key(ids,F))
                if capture is None:raise RuntimeError("Accepted wet operator has no exact assembly-width/geometry capture")
                arrays.update(capture)
            arrays.update({k: v for k, v in payload.items() if k != "F"})
            arrays.update(F_data=F.data, F_indices=F.indices, F_indptr=F.indptr, F_shape=np.array(F.shape))
            pressure = np.r_[fr.pFluid[ids], np.zeros(F.shape[1]-len(ids))]
            residual = ((fr.w[ids]-payload["old_width_m"][ids])*mesh.EltArea
                        - payload["dt_s"]*(F@pressure*mesh.EltArea + payload["source_m3_s"][ids])
                        + payload["actual_leakoff_m3"][ids])
            row.update(old_time_s=payload["old_time_s"], dt_s=payload["dt_s"],
                       local_mass_max_abs_m3=float(np.max(np.abs(residual))),
                       local_mass_l1_m3=float(np.sum(np.abs(residual))),
                       actual_leakoff_m3=float(np.sum(payload["actual_leakoff_m3"])),
                       potential_leakoff_m3=float(np.sum(payload["potential_leakoff_m3"])))
        row["min_pf_minus_pi_pa"] = float(np.min(fr.pFluid[fr.EltCrack]-fields["reservoir_pressure_pa"][fr.EltCrack]))
        leaking=np.asarray(fr.LkOff)>1e-13
        row["min_leaking_pf_minus_pi_pa"]=float(np.min(fr.pFluid[leaking]-fields["reservoir_pressure_pa"][leaking])) if np.any(leaking) else None
        if row["min_leaking_pf_minus_pi_pa"] is not None and row["min_leaking_pf_minus_pi_pa"] < 0:
            raise RuntimeError("Positive outflow leakoff occurs below layer reservoir pressure")
        filename = f"t{fr.time:013.8f}_{key[1][:10]}.npz"
        np.savez_compressed(folder / filename, **arrays)
        row["file"] = filename
        rows.append(row)
        controller.campaign_history = rows
        write_json(folder / "index.json", {"accepted_branch_only": True, "steps": rows})
        # Exact full state permits a later declared continuation without inventing
        # arrival, width history, closure or cumulative leakoff fields.
        if len(rows) == 1 or abs(float(fr.time)/10-round(float(fr.time)/10)) < 1e-8 or fr.time >= controller.config["final_time_s"]:
            path = folder / f"full_state_{fr.time:09.3f}.dill"
            with path.open("wb") as stream:
                dill.dump(fr, stream)

    def run(controller):
        mesh = controller.fracture.mesh
        controller.solid_prop.campaign_leakoff_pressure_model = controller.config.get("leakoff_pressure_model", "active_pore_floor")
        controller.solid_prop.defer_absolute_pressure_guard_to_attempt = controller.config.get("defer_absolute_pressure_guard_to_attempt", False)
        controller.solid_prop.reservoir_pressure_pa = controller.geology_provider.vector_fields(
            mesh.CenterCoor[:, 0], mesh.CenterCoor[:, 1])["reservoir_pressure_pa"].copy()
        patch = Composite(controller.output_dir / "numerical_evidence", pressure_model=controller.solid_prop.campaign_leakoff_pressure_model)
        patch.defer_absolute_pressure_guard_to_attempt = controller.solid_prop.defer_absolute_pressure_guard_to_attempt
        limiter = ActualAttemptLimit(controller.config["actual_max_dt_s"])
        linear=None
        wet=None
        limiter.journal_path=controller.output_dir/"actual_attempt_journal.jsonl"
        try:
            patch.install()
            if controller.config.get("wet_face_mobility_candidate",False):
                from numerics_v15.wet_flux_candidate import WetFlux
                wet=WetFlux(controller.output_dir/"wet_flux_candidate",patch.native.geometry).install()
                patch.wet_candidate=wet
            if controller.config.get("verified_linear_fallback",False):
                from verified_linear_fallback import VerifiedLinearFallback
                linear=VerifiedLinearFallback(controller.output_dir/"linear_fallback_evidence").install()
            controller.campaign_numerics = patch
            patch.supply.certificates.update(getattr(controller,"continuation_certificates",{}))
            limiter.install()
            return original_run(controller)
        finally:
            write_json(controller.output_dir / "actual_attempt_limits.json", {"max_dt_s": limiter.maximum_s, "events": limiter.events})
            limiter.uninstall()
            if linear is not None:linear.uninstall()
            if wet is not None:wet.uninstall()
            patch.uninstall()

    native.ExportController.output = output
    native.ExportController.run = run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT)
    install_layer_carter()
    install_history()
    try:
        summary = native.run_case(args.config.resolve(), args.output.resolve())
        print(json.dumps({"output":str(args.output),"reached_final_time":summary["reached_final_time"]}, ensure_ascii=False), flush=True)
    except BaseException:
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
