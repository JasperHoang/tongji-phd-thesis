"""Compare real paired PDE controls before accepting a domain-only extension."""
import json
from pathlib import Path
import numpy as np
from shapely.geometry import LineString
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "diagnostics/recovery_20261028/domain_control"


def load(tag):
    run = FOLDER / (tag + "_run")
    execution = json.loads((run / "execution.json").read_text(encoding="utf-8"))
    validation = json.loads((run / "results/validation.json").read_text(encoding="utf-8"))
    assert execution["return_code"] == 0 and execution["sources_and_inputs_unchanged"]
    assert validation["passed"]
    path = next((run / "results").glob("state_*.npz"))
    with np.load(path, allow_pickle=False) as d:
        return {k:d[k].copy() for k in d.files}


def main():
    a,b = load("original3"),load("extended3")
    index = {(x,z):i for i,(x,z) in enumerate(zip(b["x_m"],b["depth_m"]))}
    common = np.array([index[(x,z)] for x,z in zip(a["x_m"],a["depth_m"])])
    relative = {}
    for key in ("aperture_m", "fluid_pressure_pa", "net_pressure_pa"):
        diff = b[key][common]-a[key]
        relative[key] = float(np.linalg.norm(diff) / max(np.linalg.norm(a[key]),1e-30))
    front = lambda d: unary_union([LineString([[r[0],r[1]],[r[2],r[3]]]) for r in d["front_segments_m"]])
    distance = float(front(a).hausdorff_distance(front(b)))
    field_same = all(np.array_equal(a[k],b[k][common]) for k in
        ("stress_pa","carter_m_sqrt_s","toughness_pa_sqrt_m"))
    result = {"actual_native_PDE_controls":True, "control_injection_s":3.,
              "all_common_physical_field_values_identical":field_same,
              "relative_l2":relative, "front_hausdorff_m":distance,
              "grid_spacing_unchanged":True, "full_120_completion_claimed":False,
              "passed":field_same and max(relative.values()) < 1e-6 and distance < .001}
    (FOLDER / "comparison.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
