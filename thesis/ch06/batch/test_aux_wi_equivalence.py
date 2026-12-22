"""Compare augmented WI equations with the unchanged original physical operator."""
import sys
from pathlib import Path
import json
import numpy as np
import scipy.sparse as sp

BATCH=Path(__file__).resolve().parent
sys.path.insert(0,str(BATCH/'runtime_aux_wi/core'))
from layer_config import LayerConfig
from material_fields import MaterialFields
from examples import box_mesh,synthetic_config
from fracture_flow import V5FractureGrid
from precise_wi import AuxiliaryWIGrid
from relperm import RelPermParams,lambda_t


def main():
    records=[]
    for fracture,wi in [(True,1e-12),(True,0.),(False,1e-12)]:
        mesh=box_mesh(skew=.13,fracture=fracture)
        cfg=synthetic_config(LayerConfig.from_json(BATCH/'inputs/ds_p00_a000/config/layers.json'))
        mat=MaterialFields.from_config(cfg,mesh)
        old=V5FractureGrid(mesh,mat,p_wf=1e7,WI_per_fracture=wi)
        new=AuxiliaryWIGrid(mesh,mat,p_wf=1e7,WI_per_fracture=wi)
        p=1e7+3e6*np.sin(mesh.cell_centers[:,0]-2.3)
        pf=1e7+3e6*np.sin(mesh.face_centers[:,0]-2.3)
        q=np.linspace(-1e-8,1e-8,mesh.n_tris)
        sw=.4+.005*np.sin(mesh.cell_centers[:,1])
        rp=RelPermParams()
        mobility=lambda_t(sw,rp)
        x=old.pack(p,pf,q)
        qw=old.well_total_flux(x,mobility)
        y=new.pack(p,pf,q,qw)
        a=old.assemble(mobility,x)
        b=new.assemble(mobility,y)
        n=old.size
        schur=b[:n,:n]
        if new.size>n:
            schur=schur-b[:n,n:]@sp.diags(1/b[n:,n:].diagonal())@b[n:,:n]
        difference=schur-a
        error=float(np.max(np.abs(difference.data),initial=0)/np.max(np.abs(a.data)))
        assert error<1e-13,error
        np.testing.assert_allclose(new.well_total_flux(y,mobility),qw,rtol=1e-14,atol=1e-25)
        f0=old.phase_fluxes(x,sw,np.empty(0),mobility,2e7,rp,.4)
        f1=new.phase_fluxes(y,sw,np.empty(0),mobility,2e7,rp,.4)
        for key in vars(f0):
            np.testing.assert_allclose(getattr(f0,key),getattr(f1,key),rtol=1e-13,atol=1e-20)
        np.testing.assert_allclose(old.balance_residual(x,mobility),new.balance_residual(y,mobility)[:n],rtol=1e-13,atol=1e-20)
        residual=new.balance_residual(y,mobility)[n:]
        assert np.max(np.abs(residual),initial=0)<1e-16
        records.append({'fracture':fracture,'WI':wi,'Schur_relative_error':error,
                        'phase_fluxes_identical_to_original':True,'auxiliary_equation_max_abs':float(np.max(np.abs(residual),initial=0))})
    result={'passed':True,'purpose':'Independent Schur elimination and original-operator oil/water/injection/production comparison; no actual reservoir result replaced.', 'records':records}
    (BATCH/'aux_wi_equivalence.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
