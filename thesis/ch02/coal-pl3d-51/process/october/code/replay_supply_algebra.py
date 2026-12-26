"""Compare a repaired fixed-footprint algebraic problem; no transient restart."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import time

ROOT = Path(__file__).resolve().parents[1]
PROJECT = Path(r"G:\thesis_code\Fortran转Python_sr311")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--consistent", action="store_true", default=True)
    a = p.parse_args()
    source = a.run / "patch_evidence/pressure_observer/latest_event"
    if not (source / "state.npz").is_file():
        raise FileNotFoundError(source / "state.npz")
    a.output.mkdir(parents=True, exist_ok=False)
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["NUMBA_CACHE_DIR"] = str(Path(os.environ["TEMP"]) / "b106_front_20261008_cache")
    import numpy as np
    sys.path.insert(0, str(PROJECT / "single_fracture"))
    import bootstrap
    bootstrap.load_solver()
    from mesh_config import make_mesh
    from solver_compat import keep_matvec_vector
    from pyfrac.solid.elasticity_isotropic import load_isotropic_elasticity_matrix_toepliz
    from pyfrac.solid.solid_prop import MaterialProperties
    from pyfrac.fluid.fluid_prop import FluidProperties
    from pyfrac.properties import SimulationProperties, InjectionProperties
    from ehl_operator_cache import install_ehl_operator_cache
    from active_index_cache import install_active_index_cache
    from geology_factory import load_geology
    import pyfrac.systems.sol_sys_EHL as ehl
    source = a.run / "patch_evidence/pressure_observer/latest_event"
    event = json.loads((source / "event.json").read_text(encoding="utf-8"))
    with np.load(source / "state.npz", allow_pickle=False) as z0:
        z = {k:z0[k].copy() for k in z0.files}
    cfg = json.loads((a.run / "config.json").read_text(encoding="utf-8-sig"))
    mesh = make_mesh(cfg["mesh"])
    modulus = cfg["young_modulus_pa"] / (1 - cfg["poisson_ratio"]**2)
    C = load_isotropic_elasticity_matrix_toepliz(mesh, modulus, C_precision=np.float64, Kernel="R0")
    keep_matvec_vector(C)
    assert np.array_equal(C.C_toeplitz_coe, z["elasticity_C_toeplitz_coe"])
    C.EltTip = z["elasticity_EltTip"]
    C.FillFrac = z["elasticity_FillFrac"]
    C.tipcorr = z["elasticity_tipcorr"]
    C.enable_tip_corr = True
    geology = load_geology(cfg, a.run / "config.json")
    fields = geology.vector_fields(mesh.CenterCoor[:, 0], mesh.CenterCoor[:, 1])
    assert np.array_equal(fields["stress_pa"], z["sigma_pa"])
    mat = MaterialProperties(mesh, modulus, toughness=fields["toughness_pa_sqrt_m"],
        confining_stress=z["sigma_pa"], Carters_coef=fields["carter_m_sqrt_s"], minimum_width=float(z["wc"]))
    fluid = FluidProperties(viscosity=cfg["viscosity_pa_s"])
    sim = SimulationProperties()
    sim.frontAdvancing = "implicit"
    sim.projMethod = "LS_continousfront"
    sim.useBlockToeplizCompression = True
    sim.EHL_iter_lin_solve = True
    sim.enableRemeshing = False
    inj = InjectionProperties(cfg["injection_rate_m3_s"], mesh, source_coordinates=[0.,0.])
    old = SimpleNamespace(w=z["old_w"], pFluid=z["old_p"], wHist=z["old_wHist"],
        closed=z["old_closed"], EltCrack=z["global_ids"], mesh=mesh,
        EltChannel=np.setdiff1d(z["global_ids"],z["elasticity_EltTip"]),
        time=event["summary"].get("old_time_s", json.loads((a.run / "patch_evidence/contact_traction/iterations.jsonl").read_text().splitlines()[-1])["old_time_s"]), muPrime=fluid.muPrime)
    cache = install_ehl_operator_cache()
    indices = install_active_index_cache()
    assembly = None
    if a.consistent:
        from supply_v13.assembly_consistency import AssemblyConsistency
        assembly = AssemblyConsistency(a.output / "assembly").install()
    from supply_v13.pressure_supply import PressureSupply
    supply = PressureSupply(a.output / "supply").install()
    patch_file = ROOT / "code/deep_retry/upstream_v11/base_repairs.py"
    spec = importlib.util.spec_from_file_location("recovery_algebra_base",patch_file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    patch = module.install_repair("contact_traction", a.output / "patch")
    supply_solve = supply.install_solve()
    start = time.perf_counter()
    try:
        result = ehl.sol_sys_EHL(old,sim,fluid,mat,inj,z["to_impose"] if len(z["to_impose"]) else z["elasticity_EltTip"],z["elasticity_EltTip"],
            C,None,z["elasticity_FillFrac"],z["global_ids"],z["in_crack"],z["leakoff"],
            z["imposed_val"] if len(z["to_impose"]) else old.w[z["elasticity_EltTip"]],float(z["dt"]),z["Q"],None,
            np.zeros(len(z["elasticity_EltTip"])),np.empty((0,2),int),np.empty(0,int),inj_same_footprint=not len(z["to_impose"]))
        valid = np.ndim(result[0]) == 1
        report = {"array_return":valid,"consistent":a.consistent,"wall_s":time.perf_counter()-start,
            "old_time_s":old.time,"dt_s":float(z["dt"]),"source_run":str(a.run),
            "transient_simulation":False,"time_advanced":False,"physical_validation":False}
        if valid:
            w,pf,data=result
            report.update(min_w_m=float(w[z["global_ids"]].min()),min_fluid_pa=float(pf[z["global_ids"]].min()),
                closed_count=len(data[1]),volume_increment=float(np.sum(w-old.w)*mesh.EltArea),
                expected_increment=float(z["Q"].sum()*z["dt"]-z["leakoff"].sum()))
        (a.output/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(json.dumps(report))
    finally:
        supply_solve.uninstall()
        patch.uninstall()
        supply.uninstall()
        if assembly: assembly.uninstall()
        indices.uninstall()
        cache.uninstall()


if __name__ == "__main__":
    main()
