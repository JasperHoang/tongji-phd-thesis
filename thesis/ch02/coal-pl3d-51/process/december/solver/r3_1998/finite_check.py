"""Inspect finite fields and any changes to the three native sentinel masks after the cast warnings."""
from terminal import *

def missing(frame):
    return {k:~np.isfinite(v) for k,v in vars(frame).items() if isinstance(v,np.ndarray)
            and v.dtype.kind in 'fc' and not np.isfinite(v).all()}

def check():
    run=A/'matched'
    frames=lines(run/'capture/accepted_full_index.jsonl')
    original=A/'source/capture/checkpoint.npz'
    baseline=decode(original)
    base=missing(baseline)
    assert set(base)=={'Tarrival','TarrvlZrVrtx','implicit_inversion_sgndDist'}
    fields=['w','pFluid','pNet','Ffront','LkOff','v','FillF','sgndDist']
    for rec in frames:
        source=P(rec['full_state']['path'])
        assert sha(source)==rec['full_state']['sha256']
        frame=decode(source)
        all_masks=missing(frame)
        assert base.keys()==all_masks.keys() and all(np.array_equal(all_masks[k],base[k]) for k in base)
        assert all(np.isfinite(getattr(frame,k)).all() for k in fields)
        assert np.isfinite(frame.Tarrival[frame.EltChannel]).all()
        assert np.isfinite(frame.TarrvlZrVrtx[frame.EltCrack]).all()
        assert np.isfinite(frame.implicit_inversion_sgndDist[frame.implicit_inversion_ribbon_ids]).all()
        assert not any((v==np.iinfo(v.dtype).min).any() for v in vars(frame).values() if isinstance(v,np.ndarray) and v.dtype.kind=='i')
    log=(A/'matched.log').read_text('utf-8-sig',errors='replace')
    report=dict(passed=True,accepted_frames=len(frames),last_time_s=frame.time,
        baseline_sha256=sha(original),log_sha256=sha(A/'matched.log'),
        invalid_cast_warnings=log.count('RuntimeWarning: invalid value encountered in cast'),
        timestep_limit_warnings=log.count('WARNING:PyFrac.get_time_step'),
        fields_finite_everywhere=fields,arrival_times_finite_on_respective_support=True,
        signed_distance_finite_on_inversion_ribbon=True,nonfinite_masks_unchanged=True,
        preexisting_nonfinite_counts={k:int(v.sum()) for k,v in base.items()},
        note='Checks cover numerical arrays of each accepted fracture state. The warning trace alone does not identify the temporary array giving rise to the cast.')
    write(A/'accepted_fields_audit.json',report)
    print(report)
if __name__=='__main__':check()

