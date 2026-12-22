"""One-time conversion of the known V5 pickle to portable V6 NPZ.

Only use --source on a trusted model pickle. Production V6 runs read NPZ
with allow_pickle=False and reconstruct their displacement topology.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import pickle
from pathlib import Path
from mesh import Mesh
from mesh_tools import audit_mesh, rebuild_mechanics, save_mesh


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    digest = hashlib.sha256(args.source.read_bytes()).hexdigest()
    with args.source.open("rb") as f:
        mesh = pickle.load(f)
    print(f"Original mesh: {mesh.n_cells} cells, {mesh.n_tris} fracture triangles", flush=True)
    before = audit_mesh(mesh)
    rebuild_mechanics(mesh)
    after = audit_mesh(mesh)
    if not after["valid_displacement_topology"]:
        raise ValueError("Rebuilt mesh failed topology acceptance")
    save_mesh(mesh, args.out)
    report = {"source": str(args.source.resolve()), "source_sha256": digest,
              "output": str(args.out.resolve()), "before": before, "after": after,
              "scope": "Full production mesh topology only; no production pressure/stress solve"}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
