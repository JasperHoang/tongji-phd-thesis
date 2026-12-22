"""Reproducible affine, spatial and temporal numerical acceptance reports."""
from __future__ import annotations
import json
from dataclasses import replace
from pathlib import Path
import numpy as np
from examples import box_mesh, synthetic_config
from layer_config import LayerConfig
from material_fields import MaterialFields
from mesh_tools import load_mesh
from hmm_flow import MixedDimGrid
from numerics import solve_sparse

HERE = Path(__file__).resolve().parent


def spatial_benchmark() -> dict:
    records = []
    for n in (2, 4, 8):
        m = box_mesh(n=n, length=1, fracture=False)
        k = np.tile(np.eye(3), (m.n_cells, 1, 1))
        mat = MaterialFields(np.full(m.n_cells, 20e9), np.full(m.n_cells, .25),
                              np.full(m.n_cells, .8), np.full(m.n_cells, .1),
                              np.full(m.n_cells, 1e-11), k)
        grid = MixedDimGrid(m, mat)
        A = grid.assemble(np.ones(m.n_cells))
        p = np.zeros(grid.size)
        p[m.n_cells+grid.outer] = (m.face_centers[grid.outer]**2).sum(axis=1)
        rhs = np.r_[-6*m.cell_volumes, np.zeros(m.n_faces)] - A @ p
        p[grid.free] = solve_sparse(A[grid.free][:, grid.free], rhs[grid.free])
        exact = (m.cell_centers**2).sum(axis=1)
        error = float(np.sqrt(np.dot(m.cell_volumes, (p[:m.n_cells]-exact)**2)))
        records.append({"subdivisions": n, "cells": m.n_cells, "L2_pressure_error": error})
    orders = [float(np.log2(records[i]['L2_pressure_error']/records[i+1]['L2_pressure_error'])) for i in range(2)]
    if min(orders) < .8:
        raise AssertionError(f"Spatial benchmark failed: {orders}")
    return {"problem": "-Laplacian(p)=-6, p=x^2+y^2+z^2 on unit cube; exact Dirichlet face-center values",
            "records": records, "observed_orders": orders, "passed": True}


def temporal_benchmark() -> dict:
    from run import parse_args, build_model
    mesh = box_mesh()
    cfg = synthetic_config(LayerConfig.from_json(HERE/'config'/'layers.json'))
    final_time = 4320.
    snapshots = []
    for dt in (432., 216., 108., 54.):
        args = parse_args(['--smoke', '--dt-days', str(dt/86400), '--p-wf', '19.5'])
        sim = build_model(cfg, mesh, args)
        sim.time = replace(sim.time, mass_tol=1e-12, nonlinear_tol=1e-9)
        cuts = 0
        while sim.state.t < final_time-1e-8:
            d = sim.advance(min(dt, final_time-sim.state.t))
            cuts += d['cutbacks']
        snapshots.append((dt, sim.state.p.copy(), sim.state.Sw.copy(), cuts))
    ref_p, ref_sw = snapshots[-1][1:3]
    records = []
    for dt, p, sw, cuts in snapshots[:-1]:
        records.append({"dt_seconds": dt,
                        "pressure_RMS_error_vs_54s_Pa": float(np.sqrt(np.average((p-ref_p)**2, weights=mesh.cell_volumes))),
                        "saturation_RMS_error_vs_54s": float(np.sqrt(np.average((sw-ref_sw)**2, weights=mesh.cell_volumes))),
                        "cutbacks": cuts})
    for key in ('pressure_RMS_error_vs_54s_Pa', 'saturation_RMS_error_vs_54s'):
        if not records[2][key] < records[1][key] < records[0][key]:
            raise AssertionError(f"Temporal refinement failed for {key}: {records}")
    return {"problem": "coupled synthetic 4m, 384-tet, 8-triangle case; p0=20MPa, V5 full-fracture WI=1e-12m3 at BHP=19.5MPa",
            "final_time_seconds": final_time, "reference_dt_seconds": 54., "records": records,
            "interpretation": "decreasing differences to a finer numerical solution; not an analytic or field validation",
            "passed": True}


def production_affine_benchmark() -> dict:
    cfg = LayerConfig.from_json(HERE/'config'/'layers.json')
    mesh = load_mesh(cfg.resolve_mesh_path())
    materials = MaterialFields.from_config(cfg, mesh)
    grid = MixedDimGrid(mesh, materials)
    cf = grid.cell_faces
    signs = np.where(mesh.face_to_cells[cf, 0] == np.arange(mesh.n_cells)[:, None], 1., -1.)
    records = []
    for g in np.eye(3):
        pressure = np.r_[mesh.cell_centers @ g, mesh.face_centers @ g]
        q = grid.local_flux(pressure, np.ones(mesh.n_cells), enforce_conservation=False)
        kg = materials.permeability_tensor @ g
        exact = -signs*mesh.face_areas[cf]*np.einsum('nfi,ni->nf', mesh.face_normals[cf], kg)
        scale = np.max(np.abs(exact), axis=1)
        error = np.max(np.abs(q-exact), axis=1)/scale
        records.append({"unit_gradient": g.tolist(), "worst_cell_relative_flux_error": float(error.max()),
                        "p99_cell_relative_flux_error": float(np.percentile(error, 99))})
    if max(r['worst_cell_relative_flux_error'] for r in records) > 1e-7:
        raise AssertionError(f"Production local affine checks failed: {records}")
    return {"cells_tested": mesh.n_cells, "records": records,
            "scope": "background HMM local operator before replacing fracture faces with V5 TPFA; not the complete heterogeneous/fractured global solution or a production solve",
            "passed": True}


def run_benchmarks(include_production: bool = False) -> dict:
    result = {"spatial": spatial_benchmark(), "temporal": temporal_benchmark()}
    if include_production:
        result['production_mesh_local_affine'] = production_affine_benchmark()
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--production-mesh', action='store_true')
    parser.add_argument('--out', type=Path, default=HERE/'docs'/'numerical_benchmarks.json')
    args = parser.parse_args()
    result = run_benchmarks(args.production_mesh)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
