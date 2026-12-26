"""Repeat first step with algebraic optimization and original half-relaxation. Never commit."""
from make_branch import A,R,O,read,sha,write
from pathlib import Path
import sys
text=(A/'first_step.py').read_text('utf8')
def change(old,new):
    global text
    assert text.count(old)==1,old
    text=text.replace(old,new)
change("    plan=build_plan(args.output)","""    plan=build_plan(args.output)
    for p in [A/'algebra.py',A/'algebra_validation.json',A/'verify_algebra_case.py',A/'r2/audit_001.json']:plan['protected_sha256'][str(p)]=sha(p)
    plan.update(maximum_accepted_steps=0,mode='exact algebra reproduction, no commit')""")
change("        for step_number in range(1,2):","""        from algebra import install
        face_cache,src=install()
        assert src==read(A/'algebra_validation.json')['transformed_sources']
        for step_number in range(1,2):""")
change("                print('START MAP'","                face_cache.clear()\n                print('START MAP'")
text=text[:text.index("            checkpoint=args.output/")] + """            reference=A/'r2/step_001'
            reference_audit=read(A/'r2/audit_001.json')
            assert reference_audit['passed'] and reference_audit['prefix_rows']==269
            checks=dict(native_status=status==1,original_nine=nine==read(reference/'actual_nine_checks.json'),full_mass=cumulative==read(reference/'independent_cumulative_check.json'),all_physical_fields=archive['sha256']==reference_audit['checkpoint_sha256'],full_schema=archive['schema_sha256']==reference_audit['schema_sha256'])
            for i in range(1,outer.calls+1):
                loc=Path('native_outer')/('map_%03d'%i)
                checks['map_%d_inputs'%i]=sha(reference/loc/'fresh_map_inputs.npz')==sha(step_output/loc/'fresh_map_inputs.npz')
                checks['map_%d_solution'%i]=sha(Path(read(reference/loc/'map_result.json')['observed_snapshot']).with_suffix('.npz'))==sha(Path(read(step_output/loc/'map_result.json')['observed_snapshot']).with_suffix('.npz'))
            report.update(exact_reproduction=all(checks.values()),comparison_checks=checks)
            assert all(checks.values()),checks
            print('IDENTICAL',checks,flush=True)
""" + text[text.index("        report.update(status='bounded_original_continuation_finished'"):]
ns=dict(__file__=str(A/'verify_algebra_case.py'),__name__='_control')
exec(compile(text,str(A/'verify_algebra_case.py')+'[derived driver]','exec'),ns)
raise SystemExit(ns['main']())
