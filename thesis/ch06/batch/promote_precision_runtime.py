"""Freeze evidence for the equivalent auxiliary WI numerical representation."""
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone

BATCH = Path(__file__).resolve().parent
runtime = BATCH/'runtime_aux_wi'
evidence = [BATCH/'aux_wi_equivalence.json', BATCH/'aux_wi_actual_case_comparison.json']
evidence += [BATCH/'diagnostics'/f'aux_wi_{case}_2d'/'readback_verification_partial.json'
             for case in ('ds_m05_a015','ds_p00_a000')]
for path in evidence:
    assert json.loads(path.read_text())['passed'], str(path)
manifest = json.loads((runtime/'candidate_manifest.json').read_text())
manifest.update(status='validated_for_batch', validated_utc=datetime.now(timezone.utc).isoformat(),
                validation_files=[str(path) for path in evidence],
                saved_stress_verification='Geometry-scaled floating-point error bound and separate 0.1 Pa absolute cap; production tolerances unchanged.',
                WI_verification='Independently recomputed original nonlinear face acceptance budget; no production tolerance change.')
manifest['files_sha256'] = {str(path.relative_to(runtime)):hashlib.sha256(path.read_bytes()).hexdigest()
                            for path in sorted(runtime.rglob('*.py'))}
(runtime/'candidate_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print('Auxiliary WI runtime validated; all four evidence reports passed.')
