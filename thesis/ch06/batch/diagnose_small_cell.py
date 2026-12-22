"""Capture a failed trial for diagnosis; no production state is accepted."""
from __future__ import annotations
import os
for key in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key] = '4'
import sys
from pathlib import Path
import inspect
import json
import textwrap
import types
from dataclasses import replace
import numpy as np

BATCH = Path(__file__).resolve().parent
sys.path.insert(0,str(BATCH/'runtime'))
import compute as driver
import solver
from linear_acceleration import install, install_mixed_anderson


class Captured(Exception):
    pass


def main():
    out = BATCH/'diagnostics/ds_m05_a015_trial_1d_capture2'
    out.mkdir(parents=True,exist_ok=False)
    cfg = driver.LayerConfig.from_json(BATCH/'inputs/ds_m05_a015/config/layers.json')
    driver.configure_linear_solver('pardiso')
    install()
    sim = driver.build_model(cfg,driver.load_mesh(cfg.resolve_mesh_path()),driver.parse_args([]))
    sim.time = replace(sim.time,dt=86400.,max_iter=25,anderson_depth=4)
    install_mixed_anderson(sim)
    def capture(values):
        m = sim.mesh
        rw = values['res_w']/values['scale_w']
        ro = values['res_o']/values['scale_o']
        ids = np.argsort(np.maximum(np.abs(rw),np.abs(ro)))[-12:][::-1]
        flux = values['final_flux']
        rows=[]
        for index in ids:
            i=int(index)
            rows.append(dict(cell=i,center_m=m.cell_centers[i].tolist(),volume_m3=float(m.cell_volumes[i]),
                             pressure_Pa=float(values['next_pa'][i]),Sw=float(values['next_sw'][i]),
                             res_water_kg=float(values['res_w'][i]),res_oil_kg=float(values['res_o'][i]),
                             relative_water=float(rw[i]),relative_oil=float(ro[i]),
                             old_water_kg=float(values['inv0'].water[i]),old_oil_kg=float(values['inv0'].oil[i]),
                             water_out_kg_s=float(flux.matrix_water_out[i]),oil_out_kg_s=float(flux.matrix_oil_out[i]),
                             well_water_kg_s=float(flux.well_water_out[i]),well_oil_kg_s=float(flux.well_oil_out[i]),
                             total_face_flux_m3_s=flux.local_total_flux[i].tolist(),
                             adjacent_fractures=sim.mesh.face_is_fracture[sim.grid.cell_faces[i]].tolist()))
        record={'iteration':values['iteration'],'dt_days':values['dt']/86400,
                'mass_error':values['mass_error'],'worst_cells':rows,
                'diagnostic_only':True,'production_state_accepted':False}
        (out/'worst_cells.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
        np.savez_compressed(out/'trial_fields.npz',p_all=values['next_pa'],Sw=values['next_sw'],
                            u=values['next_u'],pore_volume=values['next_pv'],
                            old_p=values['old'].p,old_Sw=values['old'].Sw,old_u=values['old'].u,
                            old_pore_volume=values['old'].pore_volume,
                            old_water=values['inv0'].water,old_oil=values['inv0'].oil,
                            aperture_used=values['old'].aperture_hydraulic,
                            water_residual=values['res_w'],oil_residual=values['res_o'])
        print(json.dumps(record,indent=2),flush=True)
        raise Captured()
    source=textwrap.dedent(inspect.getsource(solver.HMSimulator.trial_step))
    target="        change_p = float(np.max(np.abs(delta[self.grid.is_pressure])))/self.p0"
    assert source.count(target)==1
    source=source.replace(target,"        if iteration == 20:\n            capture(locals())\n"+target)
    namespace=dict(vars(solver));namespace['capture']=capture
    exec(compile(source,str(__file__)+'::diagnostic_observer','exec'),namespace)
    sim.trial_step=types.MethodType(namespace['trial_step'],sim)
    try:
        sim.trial_step(sim.state,86400.)
    except Captured:
        return
    raise RuntimeError('Expected plateau was not captured; inspect the trial outcome.')


if __name__=='__main__':
    main()
