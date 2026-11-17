"""Read saved inputs and outputs. This script neither imports the solver nor advances a step."""

import argparse
import ast
from collections import Counter
from decimal import Decimal, localcontext
import csv
import hashlib
import json
from math import comb, isclose, pi
from pathlib import Path
import types

import numpy as np
import pandas as pd
from numpy.polynomial.legendre import leggauss
from scipy import sparse

WORK = Path(__file__).resolve().parent
ROOTS = json.loads((WORK / "source_roots.json").read_text(encoding="utf-8"))
RESEARCH = Path(ROOTS["research"])
CAMPAIGN = Path(ROOTS["campaign"])
VENDOR = Path(ROOTS["pyfrac_vendor"])
RADIAL = Path(ROOTS["radial_evidence"])
HANDOFF = RESEARCH / "handoff_H1H2"
SUPPORT = RESEARCH / "博士论文稳健性补强_20261108"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def selected_functions(path, names, namespace):
    # Read only the named function definitions. Top-level program entry points are excluded.
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in functions} == set(names)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def binomial_two_sided(a, b):
    n = a + b
    return min(1., 2 * sum(comb(n, i) for i in range(min(a, b) + 1)) / 2**n) if n else None


def model_and_events():
    layers = read_rows(CAMPAIGN / "inputs/regional_context_layers_150m.csv")
    thickness = np.array([float(r["z_bottom_m"]) - float(r["z_top_m"]) for r in layers])
    material = [(float(r["shmin_MPa"]), float(r["C_L_m_sqrts"])) for r in layers]
    interfaces = [float(layers[i]["z_top_m"]) for i in range(1, len(layers)) if material[i] != material[i-1]]
    aligned = sum(abs((z-1950.)/.5 - round((z-1950.)/.5)) < 1.e-9 for z in interfaces)
    assert len(layers) == 57 and len(interfaces) == 24 and aligned == 23
    field_dir = CAMPAIGN / "inputs/heterogeneous_q030"
    field = read_json(field_dir / "field_metadata.json")
    assert sha256(field_dir / "stress_field.npz") == field["field_sha256"]
    assert sha256(field_dir / "source_generator.py") == field["source_generator_sha256"]
    assert sha256(CAMPAIGN / "inputs/regional_context_layers_150m.csv") == field["source_layer_sha256"]
    configs = [read_json(p) for p in (CAMPAIGN / "configs_heterogeneous_q030_t120").glob("z*.json")]
    positions = sorted(c["injection_depth_m"] for c in configs)
    assert positions == list(range(1950, 2101, 3))
    assert {c["geology"]["field_sha256"] for c in configs} == {field["field_sha256"]}
    data = pd.read_parquet(RESEARCH / "events/events.parquet",
                           columns=["event_type", "min_fluid_pressure_pa", "parent_match", "cell_in_mesh", "file_id", "line_no"])
    counts = {str(k): int(v) for k, v in data.event_type.value_counts().items()}
    neg = data[data.event_type == "new_negative"]
    n_negative = int((neg.min_fluid_pressure_pa < 0).sum())
    missing_pressure = int(neg.min_fluid_pressure_pa.isna().sum())
    assert counts == {"new_negative": 225742, "infeasible": 92901, "release": 6049, "cycle": 42}
    assert n_negative == len(neg) and missing_pressure == 0
    return {
        "model": {
            "layers": len(layers), "effective_segments": 1+len(interfaces), "interfaces": interfaces,
            "center_row_aligned": aligned, "positions": len(configs), "shared_field_sha256": field["field_sha256"],
            "weighted_Young_GPa": float(np.average([float(r["E_static_GPa"]) for r in layers], weights=thickness)),
            "weighted_Poisson": float(np.average([float(r["nu_static"]) for r in layers], weights=thickness)),
            "sample_field_correlation": field["empirical_correlation_scanned_interior"],
        },
        "events": {
            "count": len(data), "by_type": counts,
            "parent_match": {str(k): int(v) for k, v in data.parent_match.value_counts().items()},
            "outside_grid": int((~data.cell_in_mesh).sum()),
            "new_negative_distinct_log_rows": len(neg[["file_id", "line_no"]].drop_duplicates()),
            "new_negative_rows_with_negative_minimum_fluid_pressure": n_negative,
            "new_negative_missing_minimum_fluid_pressure": missing_pressure,
            "new_negative_files": int(neg.file_id.nunique()),
        },
    }


def statistics():
    contact = read_json(HANDOFF / "h1_1/results_contact.json")["tests"]
    out = []
    for name in ["primary|kc", "tip|kc"]:
        test = contact[name]
        a, b = test["case_sign_effect_vs_against"]
        p = binomial_two_sided(a, b)
        assert isclose(p, test["case_sign_p_two_sided"], rel_tol=1.e-13)
        out.append({"label": name, "positions": test["n_cases"], "counts": [a,b,test["case_sign_ties"]], "p": p})
    for label, counts in [
        ("H1 all", [33,3,0]), ("H1 S1", [33,1,1]), ("H1 S2", [28,2,0]),
        ("H1 S3", [27,1,1]), ("H1 T1", [31,5,0]),
    ]:
        out.append({"label": label, "positions": sum(counts), "counts": counts,
                    "p": binomial_two_sided(*counts[:2])})
    rows = [r for r in read_rows(HANDOFF / "h2_2/h2_2_parents.csv") if r["comparison"] == "rise"]
    assert len(rows) == 24 and len({r["case"] for r in rows}) == 24
    test_file = read_json(HANDOFF / "h2_2/h2_2_tests.json")
    tests = [t for t in test_file["tests"] if t["comparison"] == "rise"]
    for t in tests:
        key = "median_pct_" + t["metric"]
        values = [float(r[key]) for r in rows if r[key]]
        values = [v for v in values if np.isfinite(v)]
        a, b = sum(v < .5 for v in values), sum(v > .5 for v in values)
        assert (a,b,len(values)-a-b) == (t["below"],t["above"],t["ties"])
        if a+b:
            assert isclose(binomial_two_sided(a,b),t["p"],rel_tol=1.e-13)
        else:
            assert t["p"] is None
    secondary = sorted([t for t in tests[1:] if t["p"] is not None], key=lambda t:t["p"])
    adjusted = 0.
    for index,t in enumerate(secondary):
        adjusted = max(adjusted,min(1.,(len(secondary)-index)*t["p"]))
        assert isclose(adjusted,t["holm_p"],rel_tol=1.e-13)
    return {"H1":out, "H2_primary":test_file["primary"], "H2_storage":test_file["storage_secondary"],
            "H2_secondary_prespecified":len(tests)-1, "H2_secondary_with_p_value":len(secondary)}


def radial_errors():
    vendor_path = VENDOR / "pyfrac/HF_reference_solutions.py"
    reference = selected_functions(vendor_path, ("M_vertex_solution","K_vertex_solution"), {"np":np})
    funcs = selected_functions(RADIAL / "analyze_radial.py", ("analytic","averaged"),
                               {"ns":reference, "types":types, "np":np, "leggauss":leggauss})
    table = read_rows(RADIAL / "data/radial_validation.csv")
    out = []
    for row in table:
        regime, n, time_s = row["regime"],int(row["n"]),float(row["t_s"])
        folder = RADIAL / "runs" / f"radial_{regime}_{n}"
        summary = read_json(folder / "result/summary.json")
        cfg = read_json(folder / "input.json")
        provenance = read_json(folder / "result/run_provenance.json")
        assert sha256(folder/"input.json") == provenance["config_source"]["sha256"]
        for source in provenance["code_files"]:
            assert sha256(Path(source["snapshot_path"])) == source["sha256"]
        with np.load(folder / "result" / f"state_{time_s:09.3f}s.npz", allow_pickle=False) as z:
            cc = np.c_[z["x_m"],z["depth_m"]-4000]
            hx,hy = float(z["hx_m"]),float(z["hy_m"])
            radius = float(np.sqrt(np.sum(z["fill_fraction"])*hx*hy/pi))
            ref_radius = float(funcs["analytic"](regime,cc,cfg,time_s)[1])
            w = z["aperture_m"]
            ref_width = funcs["averaged"](regime,cc,hx,hy,cfg,time_s)
            er = 100*abs(radius/ref_radius-1)
            ew = 100*float(np.linalg.norm(w-ref_width)/np.linalg.norm(ref_width))
            assert isclose(er,float(row["radius_error_pct"]),rel_tol=5.e-12,abs_tol=1.e-10)
            assert isclose(ew,float(row["width_L2_error_pct"]),rel_tol=5.e-12,abs_tol=1.e-10)
            expected = summary["seed_volume_m3"]+cfg["injection_rate_m3_s"]*(time_s-summary["seed_time_s"])
            relative_mass = abs(float(w.sum()*hx*hy)/expected-1)
            assert isclose(relative_mass,float(row["mass_error"]),rel_tol=1.e-6,abs_tol=1.e-14)
            history = read_rows(folder / "result/history.csv")
            maximum = max(float(x["mass_relative_error"]) for x in history)
            assert isclose(maximum,float(row["max_mass_error"]),rel_tol=1.e-13)
        out.append({"regime":regime,"n":n,"h_m":hx,"time_s":time_s,"radius_error_pct":er,
                    "width_error_pct":ew,"relative_mass_error":relative_mass,"max_history_mass_error":maximum})
    assert len(out) == 12
    return out


def barriers():
    definition = read_json(HANDOFF / "h1_3/c1_case_definition.json")["cases"]
    classify = selected_functions(RESEARCH/"scripts/c1_analyse.py", ("set_distance","classify"), {"np":np})["classify"]
    out = []
    for case, window in definition.items():
        d = read_json(HANDOFF / f"c1/z{case}.json")
        assert d["baseline_stable"] and d["reproduction"]["exact"]
        evaluation = max(1.5*window["t_B"], window["t_B"]+5.)
        assert evaluation == window["t_eval"]
        reached = d["endings"]["T"]["accepted_time_s"]
        result = classify(d["B_failure"], d["T_failure"], evaluation, reached, [])
        assert result["outcome"]==d["outcome"] and result["support"]==d["support"]
        out.append({"case":case, "evaluation_time_s":evaluation, "last_accepted_treatment_s":reached,
                    "recomputed_from_saved_summary":result, "source_file":f"z{case}.json"})
    return out


def flux_and_wet():
    analysis = SUPPORT/"analysis"
    result = read_json(analysis/"flux_summary.json")
    data = read_rows(analysis/"flux_systems.csv")
    sources = read_rows(analysis/"flux_source_files.csv")
    expected = {Path(row["path"]).resolve():row["sha256"] for row in sources}
    namespaces = selected_functions(SUPPORT/"flux_consistency.py", ("difference_flux","exact_flux","error"),
                                    {"np":np,"Decimal":Decimal,"localcontext":localcontext})
    wet_functions = selected_functions(RESEARCH/"scripts/wet_supply_capture.py",
                                       ("reconstruct_coefficients","validate_wet_matrix"),{})
    report = {}
    for label, batch_group in [("vendor",{"batchA","batchH2"}),("wet_diagnostic",{"batchH2w"})]:
        rows = [row for row in data if row["batch"] in batch_group]
        summary = result["groups"][label]
        assert len(rows)==summary["systems"]
        assert len({r["run_id"] for r in rows})==summary["runs"]
        assert sum(int(r["n"]) for r in rows)==summary["rows"]
        assert sum(int(r["infeasible_classification_changes"])+int(r["release_classification_changes"]) for r in rows)==0
        largest = max(rows,key=lambda row:float(row["max_volume_change_m3"]))
        case = RESEARCH/largest["batch"]/"capture"/largest["run_id"]
        index = [json.loads(line) for line in (case/"index.jsonl").read_text(encoding="utf-8").splitlines()]
        entry = next(x for x in index if str(x.get("sequence"))==largest["sequence"] and x.get("saved"))
        path = (case/entry["file"]).resolve()
        assert sha256(path) == expected[path]
        with np.load(path,allow_pickle=False) as z:
            p = z["p"]
            dt,area = float(z["dt"]),float(z["area"])
            F = sparse.csr_matrix((z["F_data"],z["F_indices"],z["F_indptr"]),shape=tuple(z["F_shape"]))
            old = np.asarray(F @ np.r_[p,np.zeros(F.shape[1]-len(p))]).ravel()
            new = namespaces["difference_flux"](F,p)
            assert np.all(namespaces["difference_flux"](F,np.full(len(p),3.e7))==0.)
            oldvol = (dt*old+dt*z["Q"]/area-(z["w"]-z["old_w"]))*area
            newvol = (dt*new+dt*z["Q"]/area-(z["w"]-z["old_w"]))*area
            change = float(np.max(np.abs(newvol-oldvol)))
            assert isclose(change,float(largest["max_volume_change_m3"]),rel_tol=1.e-13)
            report[label] = {"saved_totals":summary,"maximum_change_sample":str(path),
                             "sample_sha256":expected[path],"recomputed_max_volume_change_m3":change}
    wet = []
    for path, digest in expected.items():
        if "batchH2w" not in path.parts:
            continue
        assert sha256(path)==digest
        with np.load(path,allow_pickle=False) as archive:
            original = wet_functions["validate_wet_matrix"](archive)
            at_assembly = {name:archive[name] for name in archive.files}
            replacement = "wet_assembly_w"
            assert replacement in at_assembly
            wet.append({"file":str(path),"formal_valid":original["valid"],"strict_relative_error":original.get("max_relative_error"),
                        "assembly_width_field":replacement})
            at_assembly["w"]=at_assembly[replacement]
            wet[-1]["assembly_valid"]=wet_functions["validate_wet_matrix"](at_assembly)["valid"]
    assert len(wet)==30 and not any(x["formal_valid"] for x in wet) and all(x["assembly_valid"] for x in wet)
    report["wet_matrix_rebuild"]=wet
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write full JSON to this new file.")
    args = parser.parse_args()
    results = {**model_and_events(), "statistics":statistics(), "radial":radial_errors(),
               "C1_window_inputs":barriers(), "frozen_flux":flux_and_wet()}
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False))
    print(json.dumps({"model":results["model"],"events":results["events"],"statistics":results["statistics"],
                      "radial_30s":[r for r in results["radial"] if r["time_s"]==30.],
                      "flux_samples":{k:v["recomputed_max_volume_change_m3"] for k,v in results["frozen_flux"].items()
                                      if k in {"vendor","wet_diagnostic"}},
                      "wet_fields":results["frozen_flux"]["wet_matrix_rebuild"][0]},ensure_ascii=False))


if __name__ == "__main__":
    main()
