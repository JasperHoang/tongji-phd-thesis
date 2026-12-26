"""Read-only replay of the PyFrac velocity/displacement classification and rejected larger step."""
from crosscheck import *
import ast

def verify_stagnation(terminal):
    source=A/'source'
    settings=read(source/'resume.json')
    parent=decode(P(settings['parent']))
    assert sha(P(settings['parent']))==settings['parent_sha256']==sha(source/'capture/checkpoint.npz')
    vendor=P(r'G:\thesis_code\Fortran转Python_sr311\single_fracture\vendor\PyFrac-1d405d09cf41c59bb652df7f35ec2f5d276bc9c5\pyfrac')
    defaults=vendor/'default_parameters.py'
    constant=[n for n in ast.parse(defaults.read_text('utf-8-sig')).body if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='toleranceVStagnant']
    assert len(constant)==1
    tol=ast.literal_eval(constant[0].value)
    assert tol==1.e-6
    diagonal=float(parent.mesh.cellDiag)
    h=rows(source)
    dt0=float(h[-1]['time_s'])-float(h[-2]['time_s'])
    cutoff=tol*diagonal
    parent_ids=np.asarray(parent.EltTip,int)
    def mask(ids,v,dt,recorded=None):
        speed=np.asarray(v,float)
        inactive=speed*dt<cutoff
        if recorded is not None:assert np.array_equal(inactive,recorded)
        return {int(i) for i in np.asarray(ids)[inactive]}
    def window(v,st):
        v=np.asarray(v,float)
        return [float(cutoff/v[~st].min()),float(cutoff/v[st].max())]
    historical=mask(parent_ids,parent.v,dt0)
    historic_window=window(parent.v,np.isin(parent_ids,list(historical)))
    assert historic_window[0]<=dt0<historic_window[1]
    alt=A/'paced'
    assert sha(P(read(alt/'continuation_manifest.json')['checkpoint']))==settings['parent_sha256']
    rejected=[x for x in diagnostics(alt,'implicit_front/iterations.jsonl') if x['attempt']==1 and x['phase']=='extended']
    events=diagnostics(alt,'pressure_supply/iterations.jsonl')
    probe=rejected[0]
    assert probe['time_s']==parent.time
    e=probe['ehl']
    switched=historical-mask(e['alltip'],e['applied_velocity_m_s'],e['dt_s'],e['stagnant'])
    infeasible={int(i) for x in events if x['old_time_s']==parent.time and x['dt_s']==e['dt_s'] for i in x['infeasible_storage_ids']}
    assert len(switched)==13 and len(infeasible)==8 and infeasible<=switched
    large=dict(dt_s=e['dt_s'],old_time_s=parent.time,tip_cells_switching_to_propagation=sorted(switched),
               cells_with_infeasible_storage=sorted(infeasible),infeasible_subset_of_switched=True)
    run=A/'matched'
    accepted=lines(run/'capture/accepted_full_index.jsonl')
    coupled=lines(run/'coupled_acceptance.jsonl')
    maps=diagnostics(run,'implicit_front/iterations.jsonl')
    measures=[]
    for state in accepted:
        rec=next(x for x in coupled if x['time_s']==state['time_s'])
        entries=[x for x in maps if x['attempt']==rec['attempt'] and x['phase']=='extended' and x['status']==1]
        assert len(entries)>=2
        for x in entries:
            e=x['ehl']
            st=mask(e['alltip'],e['applied_velocity_m_s'],e['dt_s'],e['stagnant'])
            bounds=window(e['applied_velocity_m_s'],np.asarray(e['stagnant'],bool))
            assert bounds[0]<=e['dt_s']<bounds[1]
        measures.append(dict(attempt=rec['attempt'],committed_time_s=rec['time_s'],dt_s=e['dt_s'],successful_maps=len(entries),
                tip_count=len(e['alltip']),stagnant_count=len(st),stagnant_ids_changed_from_parent=sorted(st^historical),
                lower_inclusive_upper_exclusive_dt_s_at_current_velocity=bounds))
    if terminal:
        q=read(A/'qualified.json')
        assert q['passed'] and len(accepted)==q['new_steps'] and measures[-1]['committed_time_s']==q['raw_time_s']
    result=dict(passed=True,terminal=terminal,default_parameter_file=str(defaults),default_parameter_sha256=sha(defaults),
        original_checkpoint_sha256=settings['parent_sha256'],original_dt_s=dt0,velocity_displacement_fraction_threshold=tol,
        cell_diagonal_m=diagonal,old_tip_count=len(parent_ids),parent_stagnant_count=len(historical),
        estimated_dt_range_at_parent_velocity_s=historic_window,larger_trial=large,steps=len(measures),
        matching_original_partition=sum(not x['stagnant_ids_changed_from_parent'] for x in measures),measurements=measures,
        note='Ranges are conditional on the stated velocity. Every moving map recomputes the front, classification, pressure and supply constraints.')
    out=A/('matched_dt_final.json' if terminal else 'matched_dt_prefix.json')
    write(out,result)
    print(json.dumps({k:v for k,v in result.items() if k in ('passed','terminal','steps','estimated_dt_range_at_parent_velocity_s','larger_trial','matching_original_partition')},ensure_ascii=False))
if __name__=='__main__':verify_stagnation(len(sys.argv)==1)

