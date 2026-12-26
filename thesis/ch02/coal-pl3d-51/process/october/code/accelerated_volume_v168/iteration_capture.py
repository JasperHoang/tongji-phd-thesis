"""Bound real last linearization, native Anderson mixture and actual supply tuple.

No additional assembly/solve/check call. Only the first accepted and first
rejected precommit candidate are archived as large matrices; small native inner
return evidence is retained for every call. Capture errors never change results.
"""
from functools import wraps
from pathlib import Path
import copy,importlib,inspect,json
import numpy as np
from passive_inner_capture import PassiveInnerCapture,ah,save_tree,jwrite

class IterationCapture(PassiveInnerCapture):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.latest_inner=None;self.latest_supply=None;self.captured=set();self.capture_requests=0

    def finish_inner(self,state,result,error,bound,wall):
        artifact=save_tree(self.output/('inner_%04d'%state['sequence']),result)
        row=dict(inner_sequence=state['sequence'],supply_call=state['supply_call'],
            old_time_s=state['old_time'],dt_s=state['dt'],limited_before=state['limited_before'].tolist(),
            original_tuple=artifact,original_exception=None if error is None else type(error).__name__,
            returned_original_result_object=True,extra_EHL_calls=0,extra_assembly_calls=0,extra_linear_solves=0,
            original_system_calls=state['assembly_calls'],norms=state['norms'])
        self.event(row)
        self.latest_inner=dict(state=state,result=result,bound=bound,artifact=artifact,
            width_hash=ah(result[0]) if isinstance(result,tuple) and len(result)>=2 else None,
            pressure_hash=ah(result[1]) if isinstance(result,tuple) and len(result)>=2 else None)
        return dict(complete_failed_limited_capture=False)

    def install(self,direct_cls=None,norm_modules=None):
        super().install(direct_cls,norm_modules)
        owner=self
        mod=importlib.import_module('pyfrac.non_linear_solvers.anderson')
        code=mod.Anderson.__code__;original_check=mod.check_covergance
        @wraps(original_check)
        def check(*args,**kwargs):
            result=original_check(*args,**kwargs)
            frame=inspect.currentframe().f_back
            try:
                if owner.active is not None:
                    def capture():
                        if frame.f_code is not code:raise ValueError('Unknown Anderson caller code')
                        loc=frame.f_locals;state=owner.active
                        if state.get('actual_linear_solver_identity')!=id(loc['linear_solver']):
                            raise ValueError('Anderson/last linear solver identity mismatch')
                        last=state.get('last')
                        if last is None:raise ValueError('No actual last assembly for Anderson check')
                        x=np.array(loc['xks'][loc['indX_before']],copy=True)
                        if not np.array_equal(x,last['small']['assembly_input']):
                            raise ValueError('Anderson x_k is not last original assembly input')
                        state['anderson']=dict(x_k=x,G_k=np.array(loc['Gks'][loc['indFG']],copy=True),
                            xbar=np.array(loc['xks'][loc['indX']],copy=True),
                            omega=np.array(loc['omega_s'],copy=True),
                            fixed_point_defect=np.array(loc['Fks'][loc['indFG']],copy=True),
                            k=int(loc['k']),indFG=int(loc['indFG']),indX=int(loc['indX']),
                            solve_monolithic=bool(loc['sim_prop'].solve_monolithic),
                            original_check_result=copy.deepcopy(result),
                            assembly_ordinal=int(last['assembly_ordinal']))
                    owner.safe(capture)
            finally:del frame
            return result
        mod.check_covergance=check;self.bindings.append((mod,'check_covergance',original_check,check))
        original_supply=self.supply.solve
        @wraps(original_supply)
        def supply(function,args,kwargs,bound):
            owner.latest_supply=None;owner.latest_inner=None
            result=original_supply(function,args,kwargs,bound)
            def capture():
                inner=owner.latest_inner
                if inner is None:return
                if not isinstance(result,tuple) or len(result)<2:return
                key=(round(float(bound['Fr_lstTmStp'].time)+float(bound['timeStep']),9),ah(result[0]),ah(result[1]))
                cert=owner.supply.certificates.get(key)
                # Failed/provisional returns are not promoted to certified states.
                if cert is None:return
                if inner['width_hash']!=key[1] or inner['pressure_hash']!=key[2]:
                    raise ValueError('Last original inner tuple differs from actual certified supply return')
                leak=np.array(bound['LkOff'],copy=True)
                if ah(leak)!=cert['actual_leakoff_sha256']:raise ValueError('Actual certificate/leakoff mismatch')
                owner.latest_supply=dict(inner=inner,key=key,certificate=copy.deepcopy(cert),leakoff=leak)
            owner.safe(capture)
            return result
        self.supply.solve=supply;self.bindings.append((self.supply,'solve',original_supply,supply))
        return self

    def capture_candidate(self,candidate,guard_passed):
        self.capture_requests+=1;slot='first_passed' if guard_passed else 'first_rejected'
        if slot in self.captured:return
        def capture():
            item=self.latest_supply
            key=(round(float(candidate.time),9),ah(candidate.w),ah(candidate.pFluid))
            if item is None or item['key']!=key:raise ValueError('No exact current supply tuple for precommit candidate')
            if ah(candidate.LkOff)!=ah(item['leakoff']):raise ValueError('Precommit actual L differs from supply result')
            state=item['inner']['state'];mix=state.get('anderson')
            if mix is None:raise ValueError('No actual final Anderson frame capture')
            if mix['assembly_ordinal']!=state['last']['assembly_ordinal']:raise ValueError('Stale Anderson/assembly link')
            matrix=self.save_matrix(slot,state)
            base=self.output/'matrices'/slot
            mix_artifact=save_tree(base/'actual_anderson',mix)
            cert_artifact=save_tree(base/'actual_supply_certificate',item['certificate'])
            np.savez(base/'actual_final_fields.npz',w=candidate.w,p=candidate.pFluid,L=candidate.LkOff,
                Ltotal=candidate.LkOffTotal,front=candidate.Ffront,crack=candidate.EltCrack,
                old_ribbon=item['inner']['bound']['Fr_lstTmStp'].EltRibbon)
            jwrite(base/'candidate_binding.json',dict(time_s=float(candidate.time),
                exact_current_tuple_key=list(key),actual_leakoff_sha256=ah(candidate.LkOff),
                matrix_capture=matrix,anderson_capture=mix_artifact,certificate_capture=cert_artifact,
                original_tuple=item['inner']['artifact'],guard_passed=bool(guard_passed),
                A_is_last_linearization_at_x_k=True,A_is_reassembled_at_xbar=False,
                extra_assembly_calls=0,extra_linear_solves=0,fields_modified=False))
            self.captured.add(slot)
        self.safe(capture)

    def close(self):
        super().close()
        jwrite(self.output/'binding_report.json',dict(capture_requests=self.capture_requests,
            captured_slots=sorted(self.captured),errors=self.errors,hooks_restored=True,
            no_extra_solve=True,no_extra_assembly=True,large_matrix_slots_limit=2))
