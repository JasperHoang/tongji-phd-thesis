"""Prepare an isolated numerical-precision candidate; preserve the active batch."""
from pathlib import Path
import hashlib
import json
import shutil

BATCH=Path(__file__).resolve().parent
DEST=BATCH/'runtime_aux_wi'


def change(text,old,new,count=1):
    assert text.count(old)==count,(old,text.count(old),count)
    return text.replace(old,new)


def main():
    assert not (DEST/'candidate_manifest.json').exists()
    for p in (BATCH/'runtime').rglob('*.py'):
        target=DEST/p.relative_to(BATCH/'runtime')
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(p,target)
    path=DEST/'core/solver.py'
    text=path.read_text(encoding='utf-8')
    text=change(text,'from fracture_flow import V5FractureGrid','from precise_wi import AuxiliaryWIGrid as V5FractureGrid')
    text=change(text,'    step: int = 0\n','    step: int = 0\n    well_flux: np.ndarray | None = None\n')
    text=change(text,'        self.initial_mass = self.inventories(self.state)[0].total()',
                '        self.state.well_flux = np.zeros(mesh.n_cells)\n        self.initial_mass = self.inventories(self.state)[0].total()')
    text=change(text,'pa = self.grid.pack(old.p, old.p_face, old.fracture_flux)',
                'pa = self.grid.pack(old.p, old.p_face, old.fracture_flux, old.well_flux)')
    text=change(text,'np.zeros(m.n_faces)], format=\'csr\')','np.zeros(self.grid.size-m.n_cells)], format=\'csr\')')
    text=change(text,'                balance = inv.total()+new.cumulative_surface_mass+new.cumulative_boundary_mass-self.initial_mass',
                '                new.well_flux = final_flux.well_total_out.copy()\n                balance = inv.total()+new.cumulative_surface_mass+new.cumulative_boundary_mass-self.initial_mass')
    path.write_text(text,encoding='utf-8')

    path=DEST/'predictive_guess.py'
    text=path.read_text(encoding='utf-8')
    text=change(text,'sim.grid.pack(old.p,old.p_face,old.fracture_flux)','sim.grid.pack(old.p,old.p_face,old.fracture_flux,old.well_flux)')
    text=change(text,'sim.grid.pack(previous.p,previous.p_face,previous.fracture_flux)','sim.grid.pack(previous.p,previous.p_face,previous.fracture_flux,previous.well_flux)')
    text=change(text,'self.grid.pack(old.p, old.p_face, old.fracture_flux)','self.grid.pack(old.p, old.p_face, old.fracture_flux, old.well_flux)')
    path.write_text(text,encoding='utf-8')

    path=DEST/'verify_run.py'
    text=path.read_text(encoding='utf-8')
    text=change(text,'sim.grid.pack(state.p,state.p_face,state.fracture_flux)',
                'sim.grid.pack(state.p,state.p_face,state.fracture_flux,state.well_flux)')
    text=change(text,'            assert np.max(np.abs(mismatch)) < drop_tolerance',
                "            assert np.max(np.abs(mismatch)) < drop_tolerance\n            wi_cells = sim.grid.well_active\n            wi_drop = state.well_flux[wi_cells]/(sim.grid.wi[wi_cells]*mobility[wi_cells])\n            wi_mismatch = state.p[wi_cells]-sim.p_wf-wi_drop\n            assert np.max(np.abs(wi_mismatch),initial=0) < drop_tolerance\n            record['WI_law_max_pressure_error_Pa'] = float(np.max(np.abs(wi_mismatch),initial=0))")
    path.write_text(text,encoding='utf-8')

    path=DEST/'compute.py'
    text=path.read_text(encoding='utf-8')
    text=change(text,"end_day=opts.end_day, requested_dt_days=2., math_threads=4,",
                "end_day=opts.end_day, requested_dt_days=2., math_threads=4,\n                    numerical_representation='Auxiliary WI flux unknowns; exact elimination recovers original V5 WI law; physical parameters and tolerances unchanged',")
    path.write_text(text,encoding='utf-8')
    files={}
    for path in DEST.rglob('*.py'):
        compile(path.read_text(encoding='utf-8'),str(path),'exec')
        files[str(path.relative_to(DEST))]=hashlib.sha256(path.read_bytes()).hexdigest()
    manifest={'status':'candidate_not_yet_validated','physical_parameter_changes':False,
              'mesh_changes':False,'acceptance_tolerance_changes':False,
              'purpose':'Retain WI flux precision in tiny cells; augmented system is algebraically equivalent.',
              'files_sha256':files}
    (DEST/'candidate_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Isolated auxiliary-WI runtime prepared; syntax checked. Active runtime unchanged.')


if __name__=='__main__':main()
