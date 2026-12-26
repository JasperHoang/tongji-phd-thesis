"""At most3 actual accepted native outputs; no production adoption or final claim."""
from pathlib import Path
import json,sys,os
HERE=Path(__file__).resolve().parent;O=HERE.parents[1];A=O/'a157'
PROJECT=Path(r'G:\thesis_code\Fortran转Python_sr311')
def bounded_run(original,record_path,maximum=3):
    def run(controller,*args,**kwargs):
        initial=controller.output_history.journal_count
        previous=controller.sim_prop.terminating_criterion
        def within_budget(fr):return previous(fr) and controller.output_history.journal_count-initial<maximum
        controller.sim_prop.terminating_criterion=within_budget
        try:return original(controller,*args,**kwargs)
        finally:
            controller.sim_prop.terminating_criterion=previous
            record=dict(purpose='bounded_precommit_original_retry_diagnostic',maximum_accepted_outputs=maximum,
                actual_output_count=controller.output_history.journal_count-initial,controller_run_original=True,
                original_terminating_criterion_restored=True,physical_states_adopted=0,formal_completion_claimed=False,
                note='The outer loop stops only after complete original accepted output+commit. Failed attempts still use the original24 distinct-halved retries.')
            Path(record_path).write_text(json.dumps(record,indent=2),'utf-8')
    return run
def main():
    plan=json.loads((A/'candidate_plan.json').read_text('utf-8'))
    script_index=plan['command'].index(str(Path(__file__).resolve()));expected=plan['command'][script_index+1:]
    if sys.argv[1:]!=expected:raise RuntimeError('Bounded diagnostic argv differs from exact plan')
    sys.path[:0]=[str(PROJECT/'single_fracture'),str(HERE),str(O/'code')]
    import run as native
    import pyfrac.controller as controller
    original=controller.Controller.run
    wrapped=bounded_run(original,A/'accepted_output_budget.json',3);controller.Controller.run=wrapped
    try:
        import high_rate_continue_full_state as entry
        return entry.main()
    finally:
        if controller.Controller.run is not wrapped:raise RuntimeError('Foreign bounded-run wrapper')
        controller.Controller.run=original
if __name__=='__main__':raise SystemExit(main())
