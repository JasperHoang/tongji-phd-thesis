"""Audit paired, completed pilot production against the pre-production freeze."""
from __future__ import annotations
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(path: Path) -> dict:
    return json.loads(path.read_text("utf-8"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> dict:
    frozen = read(ROOT / "predictions/prediction_freeze.json")
    expected_config = frozen["config"]
    frozen_code = {name.replace("\\", "/"): value for name, value in frozen["code_sha256"].items()}
    records, pairs = [], []
    for prediction in frozen["cases"]:
        case = prediction["case_id"]
        init_path = ROOT / "predictions" / (case + "_initial_fields.npz")
        assert sha(init_path) == frozen["initial_field_sha256"][init_path.name]
        results = {}
        with np.load(init_path, allow_pickle=False) as initial:
            for mode in ("actual", "infinite"):
                folder = ROOT / "productivity" / (case + "_s1_" + mode)
                if not (folder / "summary.json").exists():
                    raise RuntimeError("Production not yet completed: " + folder.name)
                assert not (folder / "execution_failure.json").exists(), folder.name
                summary = read(folder / "summary.json")
                config = dict(summary["config"])
                config["mode"] = "actual"
                assert config == expected_config, "Model/schedule differs from pre-production definition"
                for name, fingerprint in summary["code_sha256"].items():
                    assert fingerprint == frozen_code["productivity/" + name], name
                assert summary["inputs"]["snapshot_sha256"] == prediction["snapshot_sha256"]
                assert summary["inputs"]["proppant_sha256"] == prediction["proppant_sha256"]
                checks = summary["checks"]
                assert checks["mass_err"] <= 1e-6 and checks["fm_err"] <= 1e-6
                assert checks["max_lin_residual"] <= 1e-8
                assert checks["boundary_D_over_dp"] <= .05
                assert checks["contact_vs_area"] <= 1e-8
                assert checks["inflow_vs_Qfm"] <= 1e-8 and checks["depletion_vs_Qfm"] <= 1e-6
                assert abs(summary["model"]["fracture_area_m2"] - prediction["A_raster_m2"]) < 1e-6
                with np.load(folder / "fields.npz", allow_pickle=False) as fields:
                    assert np.array_equal(fields["pl3d_row"], initial["row"])
                    assert np.array_equal(fields["pl3d_col"], initial["col"])
                    assert np.array_equal(fields["perf"], initial["perf"])
                    if mode == "actual":
                        assert np.array_equal(fields["C0_um2cm"], initial["C_init_um2cm"])
                    assert np.all(np.isfinite(fields["D_frac_Pa"]))
                    assert np.all(fields["D_frac_Pa"] >= -3.) and np.all(fields["D_frac_Pa"] <= 3e6+3.)
                rows = list(csv.DictReader((folder / "timeseries.csv").open(encoding="utf-8-sig")))
                t = np.array([float(r["t_day"]) for r in rows])
                rate = np.array([float(r["q_sc_m3d"]) for r in rows])
                cumulative = np.array([float(r["Np_sc_m3"]) for r in rows])
                assert abs(t[-1]-30) < 1e-8 and np.all(np.diff(t) > 0)
                assert np.all(np.isfinite(rate)) and np.all(rate >= 0) and np.all(np.diff(cumulative) >= 0)
                assert abs(cumulative[-1]-summary["report"]["30d"]["Np_sc_m3"]) < 1e-8
                results[mode] = summary
                records.append({"run": folder.name, "passed": True, **checks,
                                "warnings": summary["warnings"],
                                "frozen_geometry_proppant_and_initial_conductivity_match": True,
                                "complete_hydraulic_contact_area_retained": True,
                                "Ap_used_as_extra_production_multiplier": False,
                                "source_sha256": {name: sha(folder/name) for name in
                                                  ("summary.json", "fields.npz", "timeseries.csv")}})
        row = {"case_id": case, "P_C_frozen_m3": prediction["P_C_m3"],
               "P_p_frozen_m3": prediction["P_p_m3"], "A_p_m2": prediction["A_p_raster_m2"],
               "A_full_hydraulic_m2": prediction["A_raster_m2"]}
        for day in (1, 3, 7, 15, 30):
            actual = results["actual"]["report"][f"{day}d"]["Np_sc_m3"]
            infinite = results["infinite"]["report"][f"{day}d"]["Np_sc_m3"]
            row.update({f"Np_actual_{day}d_m3": actual, f"Np_infinite_{day}d_m3": infinite,
                        f"eta_C_{day}d": actual/infinite})
        pairs.append(row)
    result = {"completed_utc": datetime.now(timezone.utc).isoformat(), "passed": True,
              "production_runs": len(records), "pairs": pairs, "checks": records,
              "formal134_started": (ROOT/"formal134/launch.json").exists(),
              "scope": "Two zero-leakoff controls only. Numerical/interface consistency; not a layered-leakoff comparison, new grid-convergence study, field calibration or 134-position ranking validation."}
    (ROOT/"productivity/paired_verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf-8")
    with (ROOT/"productivity/paired_results.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pairs[0])); writer.writeheader(); writer.writerows(pairs)
    print(json.dumps({"passed":True, "pairs":pairs}, ensure_ascii=False))
    return result


if __name__ == "__main__":
    main()
