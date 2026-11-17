"""Independently gate actual accepted hydraulic history before downstream use."""
from pathlib import Path
import csv
import hashlib
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from scipy.sparse import csr_matrix
from continuation_segments import history_segments, settings_at
from atomic_reports import atomic_json


def verify(directory: Path, expected_time=120., *, write_report=True):
    summary = json.loads((directory / "summary.json").read_text("utf-8"))
    rows = list(csv.DictReader((directory / "history.csv").open(encoding="utf-8-sig", newline="")))
    index = json.loads((directory / "accepted_history/index.json").read_text("utf-8"))["steps"]
    assert len(index) == len(rows)
    assert summary["reached_final_time"] and abs(index[-1]["time_s"]-expected_time) < 1e-8
    segments = history_segments(summary, expected_time)
    max_mass = max(float(row["mass_relative_error"]) for row in rows)
    assert max_mass <= 1e-6
    assert all(row["boundary_clear"] == "True" and row["nonnegative_aperture"] == "True" for row in rows)
    prev = None
    minimum_p, minimum_dp = np.inf, np.inf
    minimum_leaking_dp=np.inf
    max_local, min_width, total_leak, potential_leak = 0., np.inf, 0., 0.
    native_flux_max_relative_residual = 0.
    valve_model=summary["config"].get("leakoff_pressure_model")=="bounded_outflow_valve"
    max_valve_pressure_violation=0.
    wet_checked_states=0;wet_reconstruction_max_relative=0.
    for entry in index:
        path = directory / "accepted_history" / entry["file"]
        with np.load(path, allow_pickle=False) as a:
            w, p, active = a["width_m"], a["pressure_pa"], a["active"]
            assert hashlib.sha256(w.tobytes()).hexdigest() == entry["state_key"][1]
            assert hashlib.sha256(p.tobytes()).hexdigest() == entry["state_key"][2]
            assert np.all(np.isfinite(w)) and np.all(np.isfinite(p[active])) and np.all(w >= -1e-10) and np.all(p[active] >= 0)
            minimum_p = min(minimum_p, float(p[active].min()))
            min_width = min(min_width, float(w.min()))
            minimum_dp = min(minimum_dp, float(np.min(p[active]-a["reservoir_pressure_pa"][active])))
            if prev is not None:
                assert abs(float(a["old_time_s"])-prev[0]) < 1e-8
                assert np.array_equal(a["old_width_m"], prev[1])
                settings=settings_at(segments,float(a["old_time_s"]))
                step_cap=settings["max_dt_s"]
                assert 0 < float(a["dt_s"]) <= step_cap+1e-8
                ids = a["ids"]
                F = csr_matrix((a["F_data"], a["F_indices"], a["F_indptr"]), shape=tuple(a["F_shape"]))
                n, area, dt = len(ids), float(a["hx_m"]*a["hy_m"]), float(a["dt_s"])
                wet_expected=settings["wet_face_mobility_candidate"]
                if wet_expected:assert "wet_assembly_width_m" in a.files, "Missing actual wet-assembly capture"
                if "wet_assembly_width_m" in a.files:
                    from numerics_v15.wet_flux_candidate import matrix
                    rebuilt=matrix(a["wet_assembly_width_m"],ids,float(a["wet_mu_prime"]),
                                   a["wet_global_neighbors"],float(a["hx_m"]),float(a["hy_m"]),
                                   a["wet_in_crack"],a["wet_local_neighbors"],
                                   a["wet_area_fraction"],a["wet_face_fraction"]).tocsr()
                    difference=(rebuilt-F).tocsr()
                    scale=max(float(np.max(np.abs(F.data),initial=0.)),1e-300)
                    relative=float(np.max(np.abs(difference.data),initial=0.))/scale
                    assert relative <= 1e-12, "Wet matrix does not match its actual assembly width/geometry"
                    assert not np.any((a["wet_area_fraction"]<=0)&(a["wet_assembly_width_m"]>1e-12)), "Positive assembly width outside wetted area"
                    wet_reconstruction_max_relative=max(wet_reconstruction_max_relative,relative)
                    wet_checked_states+=1
                assert not np.any(F[:, n:].data)
                D = F[:, :n]-F[:, :n].T
                assert max(np.abs(D.data), default=0.) < 1e-18
                assert np.max(np.abs(np.asarray(F.sum(1)).ravel())) < 1e-18
                L, cap = a["actual_leakoff_m3"], a["potential_leakoff_m3"]
                assert np.min(L) >= -1e-13 and np.max(L-cap) <= 1e-13
                leaking=L>1e-13
                if np.any(leaking):
                    minimum_leaking_dp=min(minimum_leaking_dp,float(np.min(p[leaking]-a["reservoir_pressure_pa"][leaking])))
                if valve_model:
                    valid=ids[cap[ids]>1e-13]
                    dp=p[valid]-a["reservoir_pressure_pa"][valid]-1.
                    lower=L[valid]<=1e-13
                    upper=(cap[valid]-L[valid])<=1e-13
                    middle=~(lower|upper)
                    violation=max(float(np.max(dp[lower],initial=0.)),float(np.max(-dp[upper],initial=0.)),float(np.max(np.abs(dp[middle]),initial=0.)))
                    max_valve_pressure_violation=max(max_valve_pressure_violation,violation)
                residual = ((w[ids]-a["old_width_m"][ids])*area - dt*(F[:, :n]@p[ids]*area+a["source_m3_s"][ids])+L[ids])
                max_local = max(max_local, float(np.abs(residual).max()))
                native_flux_max_relative_residual = max(native_flux_max_relative_residual,
                    float(np.abs(residual).sum()/max(dt*np.sum(a["source_m3_s"]), 1e-15)))
                total_leak += float(L.sum())
                potential_leak += float(cap.sum())
            prev = float(a["time_s"]), w.copy()
    assert abs(total_leak-summary["final"]["leakoff_m3"]) < 1e-9
    assert not np.isfinite(minimum_leaking_dp) or minimum_leaking_dp >= -.01
    assert native_flux_max_relative_residual <= 1e-3, "Local assembly residual exceeds 0.1% of injected step volume"
    assert max_valve_pressure_violation <= .01, "Bounded outward-flux pressure conditions fail"
    result = {"passed": True, "time_s": expected_time, "accepted_states": len(index),
              "history_segments":segments,
              "max_global_mass_relative_error": max_mass, "min_fluid_pressure_pa": minimum_p,
              "min_pf_minus_pi_pa": minimum_dp, "min_width_m": min_width,
              "min_leaking_pf_minus_pi_pa":minimum_leaking_dp if np.isfinite(minimum_leaking_dp) else None,
              "max_local_assembly_residual_m3": max_local,
              "max_local_L1_residual_over_injected_step_volume": native_flux_max_relative_residual,
              "local_L1_relative_acceptance_limit":1e-3,"valve_conditions_checked":valve_model,
              "maximum_valve_pressure_violation_pa":max_valve_pressure_violation,
              "wet_matrix_actual_assembly_states_checked":wet_checked_states,
              "wet_matrix_reconstruction_max_relative":wet_reconstruction_max_relative,
              "actual_leakoff_m3": total_leak, "potential_leakoff_m3": potential_leak,
              "limited_leakoff_fraction": (1-total_leak/potential_leak) if potential_leak else 0.,
              "all_steps_flux_symmetric_and_closed": True, "all_steps_materials_audited_at_output": True,
              "scope": "Numerical consistency checks; grid/time convergence and field calibration are separate."}
    if write_report:
        atomic_json(directory / "hydraulic_acceptance.json",result)
    return result


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1]), float(sys.argv[2]) if len(sys.argv)>2 else 120.), indent=2))
