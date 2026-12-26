"""Prepare a frozen-field domain extension and paired short numerical control."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    target = ROOT / "diagnostics/recovery_20261028/domain_control"
    target.mkdir(parents=True, exist_ok=False)
    original_path = ROOT / "configs_heterogeneous_q030_t120/z1989.json"
    original = json.loads(original_path.read_text(encoding="utf-8"))
    extended = deepcopy(original)
    extended["mesh"]["y_bounds_m"] = [-55., 55.]
    extended["mesh"]["ny"] = 221
    records = {}
    for name, value in (("original3", original), ("extended3", extended), ("extended120", extended)):
        config = deepcopy(value)
        if name.endswith("3"):
            config["final_time_s"] = 3.344488330205279
            config["snapshot_times_s"] = [3.344488330205279]
        p = target / (name + ".json")
        p.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        records[name] = {"path": p.relative_to(ROOT).as_posix(),
                         "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    assert {k:v for k,v in original.items() if k != "mesh"} == {
        k:v for k,v in extended.items() if k != "mesh"}
    assert extended["mesh"]["nx"] == original["mesh"]["nx"] == 161
    assert (extended["mesh"]["y_bounds_m"][1] - extended["mesh"]["y_bounds_m"][0]) / (extended["mesh"]["ny"] - 1) == .5
    receipt = {"original_config_sha256": hashlib.sha256(original_path.read_bytes()).hexdigest(),
               "only_full_duration_change": "y_bounds_m[-40,40]→[-55,55], ny161→221",
               "physical_grid_spacing_m": [1., .5], "new_random_field": False,
               "Carter_coefficients_changed": False, "original_physics_except_computational_domain_identical": True,
               "paired_short_control_required": True, "files": records}
    (target / "preparation.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == "__main__":
    main()
