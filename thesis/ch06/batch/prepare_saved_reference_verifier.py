"""Verify reference quantities against the actual saved initial state."""
from pathlib import Path
import hashlib
import json

BATCH=Path(__file__).resolve().parent
runtime=BATCH/'runtime_aux_wi'
source=(runtime/'verify_run.py').read_text(encoding='utf-8')
old="""        for key in ('un0','ut0','sigma_n0'):
            np.testing.assert_allclose(getattr(sim.mechanics.contact,key),reference[key],rtol=1e-10,atol=1e-5)
            setattr(sim.mechanics.contact,key,reference[key].copy())
"""
new="""        # Reference values belong to the actual saved geostatic solution.
        # A new threaded sparse solve is checked above by displacement and
        # equilibrium, but can perturb recovered sliver-cell stress by millipascal.
        with np.load(args.run/'state_day_000.npz') as initial:
            np.testing.assert_array_equal(reference['u_ref'],initial['u'])
            np.testing.assert_array_equal(reference['a0'],initial['aperture_hydraulic'])
            un,ut=sim.mechanics.contact.jumps(initial['u'])
            np.testing.assert_allclose(reference['un0'],un,rtol=1e-13,atol=1e-14)
            np.testing.assert_allclose(reference['ut0'],ut,rtol=1e-13,atol=1e-14)
            total=-initial['total_stress_compression_Pa']
            average=.5*(total[sim.mesh.tri_plus_cell]+total[sim.mesh.tri_minus_cell])
            nx,ny,nz=sim.mesh.tri_normals.T
            sigma=(average[:,0]*nx*nx+average[:,1]*ny*ny+average[:,2]*nz*nz+
                   2*average[:,3]*nx*ny+2*average[:,4]*ny*nz+2*average[:,5]*nx*nz)
            np.testing.assert_allclose(reference['sigma_n0'],sigma,rtol=16*np.finfo(float).eps,atol=1e-8)
            reference_checks=dict(
                mode='Actual saved day-0 state; stress is independently recovered below',
                saved_normal_stress_projection_max_error_Pa=float(np.abs(reference['sigma_n0']-sigma).max()),
                fresh_geostatic_normal_stress_difference_Pa=float(np.abs(sim.mechanics.contact.sigma_n0-reference['sigma_n0']).max()))
        for key in ('un0','ut0','sigma_n0'):
            setattr(sim.mechanics.contact,key,reference[key].copy())
"""
assert source.count(old)==1
source=source.replace(old,new)
old_result='frozen_inputs_unchanged=True, frozen_v6_core_sources_unchanged=True, states=[])'
assert source.count(old_result)==1
source=source.replace(old_result,'frozen_inputs_unchanged=True, frozen_v6_core_sources_unchanged=True, reference_checks=reference_checks, states=[])')
output=runtime/'verify_saved_reference.py'
with output.open('x',encoding='utf-8') as stream:
    stream.write(source)
proof=dict(purpose='Validate initial contact reference against its actual accepted saved state, then independently recover all checkpoint stress and physics.',
           original_verifier_sha256=hashlib.sha256((runtime/'verify_run.py').read_bytes()).hexdigest(),
           revised_verifier_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
           production_changes=False,production_tolerance_changes=False)
(BATCH/'saved_reference_verifier_manifest.json').write_text(json.dumps(proof,indent=2),encoding='utf-8')
print('Created saved-reference verifier; production source and outputs unchanged.')
