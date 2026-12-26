"""Render a qualified pilot separately without changing main campaign selection."""
import argparse
import json
from pathlib import Path

import recovery_audit
import render_results as render

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    args = parser.parse_args()
    run = ROOT / "diagnostics/recovery_20261028/pilots_b" / args.case
    qualification = recovery_audit.inspect(run, True)
    if not (qualification["passed"] and qualification["completed"]):
        raise RuntimeError("Pilot is not a fully qualified 120s result")
    campaign = render.read_json(ROOT / "campaign.json")
    entry = next(c for c in campaign["cases"] if c["case_id"] == args.case).copy()
    for key in ("terminal_snapshot_audit", "completion_basis", "completion_qualification"):
        entry.pop(key, None)
    entry.update(run_directory=run.relative_to(ROOT).as_posix(),
        source_run_config=(run / "config.json").relative_to(ROOT).as_posix(),
        config=f"configs_heterogeneous_q030_t120/{args.case}.json",
        numerical_variant="implicit_consistent_carter_v12")
    output = ROOT / "diagnostics/recovery_20261028/qualified_previews"
    output.mkdir(parents=True, exist_ok=True)
    layers = render.load_layers(ROOT, campaign["metadata"])
    row, frames = render.inspect_case(output, entry, campaign["metadata"], layers, data_root=ROOT)
    assert row["status"] == "completed"
    target = next(path for time,path in frames if abs(time-120.34448833020528) < 1e-8)
    figure = output / (args.case + "_120s.png")
    render.style()
    render.render_frame(target,figure,row,layers,max(5.,row["max_aperture_mm"]),terminal=True)
    (output / (args.case + "_audit.json")).write_text(json.dumps(qualification,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"figure":str(figure),"qualification":qualification},ensure_ascii=False))


if __name__ == "__main__":
    main()
