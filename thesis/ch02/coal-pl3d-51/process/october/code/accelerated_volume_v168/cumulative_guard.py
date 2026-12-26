"""Add the already-enforced strict whole-history mass gate before commit.

The original six local checks and all physical fields remain untouched. The
1e-6 gate is from original prepare_prefix/staged_seal, not the legacy variable
validator's separate 1e-3 constant. Neither constant is modified.
"""
import copy,json,math
from pathlib import Path
import numpy as np
from volume_schedule import pumped
from precommit_guard import PrecommitOutputGuard

LIMIT=1.e-6
REJECTION='Original strict seed-based cumulative mass gate failed before commit'

def cumulative_measure(fr,config,seed_time,seed_volume):
    added=float(pumped(config,float(fr.time),float(seed_time)))
    volume=float(np.sum(fr.w)*fr.mesh.EltArea)
    leakoff=float(np.sum(fr.LkOffTotal))
    total=float(seed_volume)+added
    if not all(math.isfinite(x) for x in (volume,leakoff,total,added)) or total<=0:
        raise ValueError('Nonfinite or nonpositive original cumulative mass inputs')
    # Algebra and operation order match staged_seal.audit_step.
    error=abs(volume+leakoff-float(seed_volume)-added)/max(abs(total),1.e-12)
    return dict(time_s=float(fr.time),seed_time_s=float(seed_time),seed_volume_m3=float(seed_volume),
        pumped_since_seed_m3=added,actual_volume_m3=volume,cumulative_leakoff_m3=leakoff,
        cumulative_relative_error=float(error),limit=LIMIT,passed=bool(error<=LIMIT))

def validate_history(rows,config,seed_time,seed_volume):
    """Every existing row must pass; a later return below the limit cannot erase a failure."""
    maximum=0.
    for number,row in enumerate(rows,1):
        total=float(seed_volume)+pumped(config,float(row['time_s']),float(seed_time))
        value=abs(float(row['volume_m3'])+float(row['leakoff_m3'])-total)/max(abs(total),1.e-12)
        if not math.isfinite(value) or value>LIMIT:
            raise ValueError('Source historical cumulative gate failed at row '+str(number))
        maximum=max(maximum,value)
    if not rows:raise ValueError('No original history supplied')
    return dict(rows=len(rows),maximum_cumulative_relative_error=maximum,passed=True)

class CumulativePrecommitGuard(PrecommitOutputGuard):
    def __init__(self,accepted,accepted_module,serializer,output,*,config,seed_time,seed_volume,rows,old):
        self.config=copy.deepcopy(config);self.seed_time=float(seed_time);self.seed_volume=float(seed_volume)
        source_history=validate_history(rows,self.config,self.seed_time,self.seed_volume)
        source_state=cumulative_measure(old,self.config,self.seed_time,self.seed_volume)
        if not source_state['passed']:raise ValueError('Starting full state fails cumulative gate')
        if float(rows[-1]['time_s'])!=float(old.time):raise ValueError('History and current full state differ')
        super().__init__(accepted,accepted_module,serializer,output)
        self.observation=None
        original_validate=self.validate
        def validate(observer,fr):
            passed=False
            try:
                certificate=original_validate(observer,fr)  # the exact original six checks first
                measure=cumulative_measure(fr,self.config,self.seed_time,self.seed_volume)
                measure.update(original_six_checks_passed=True,
                    certificate_key=list(accepted_module.state_key(fr.time,fr.w,fr.pFluid)))
                with (self.output/'cumulative_checks.jsonl').open('a',encoding='utf-8') as stream:
                    stream.write(json.dumps(measure,allow_nan=False)+'\n')
                if not measure['passed']:raise RuntimeError(REJECTION)
                passed=True
                return certificate
            finally:
                if self.observation is not None:
                    self.observation.capture_candidate(fr,passed)
        self.validate=validate
        self.rejection_messages=set(self.rejection_messages)|{REJECTION}
        (self.output/'cumulative_scope.json').write_text(json.dumps(dict(
            threshold_source='unchanged prepare_prefix and staged_seal.audit_step strict cumulative gate',
            cumulative_limit=LIMIT,legacy_validator_constant_unchanged=True,
            original_six_AST_checks_unchanged=True,old_volume_never_used_as_seed=True,
            source_history=source_history,source_full_state=source_state,
            actual_segmented_schedule=self.config.get('injection_schedule'),
            candidate_fields_changed=False,original_retry_status=5),indent=2),'utf-8')
