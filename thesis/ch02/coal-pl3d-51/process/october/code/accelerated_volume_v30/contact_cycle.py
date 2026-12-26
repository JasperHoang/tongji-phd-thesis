"""Reject an exactly repeated contact system, preserving successful solves.

The v30 loop warm-starts later contact iterations. The native loop restarts the nonlinear guess from the same old fracture on
each contact-set iteration. Repeating its identical contact IDs and imposed
widths recreates the same deterministic system. Early failure lets the
controller retry a smaller dt instead of repeating this cycle 100 times.
No contact constraint, tolerance, pressure or aperture is relaxed.
"""
import ast
import hashlib
import json
from pathlib import Path
import numpy as np


def warm_contact_guess(default, width, pressure, old, free, active, tips, sim):
    if sim.solve_monolithic:
        return default
    guess=np.array(default,copy=True)
    nf=len(free); order=np.r_[active,tips]
    if guess.size != nf+len(order):
        raise ValueError('Unexpected contact guess layout')
    guess[:nf]=width[free]-old.w[free]
    guess[nf:]=pressure[order]-(old.pFluid[order] if sim.solveDeltaP else 0.)
    if not np.isfinite(guess).all():
        raise ValueError('Nonfinite prior contact iterate')
    return guess


class ContactCycle:
    def __init__(self,base,output):
        self.base=base;self.output=Path(output);self.output.mkdir(parents=True,exist_ok=False)
        self.events=[]

    def repeated(self,seen,ids,width,old_time,dt,iteration,previous_width=None,previous_pressure=None):
        key=(np.asarray(ids,dtype=np.int64).tobytes(),np.asarray(width,dtype=np.float64).tobytes(),
             None if previous_width is None else np.asarray(previous_width).tobytes(),
             None if previous_pressure is None else np.asarray(previous_pressure).tobytes())
        if key in seen:
            row={'old_time_s':float(old_time),'dt_s':float(dt),'iteration':int(iteration),
                 'contact_ids':np.asarray(ids,int).tolist(),'exact_repeat':True,
                 'action':'reject_EHL_trial_before_repeating_identical_system',
                 'accepted_fields_modified':False}
            self.events.append(row)
            with (self.output/'cycles.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps(row)+'\n')
            return True
        seen.add(key)
        return False

    def install(self):
        from active_index_cache import _replacement_function
        core=self.base.installed
        original_source=(self.base.output_dir/'contact_ids_function.py').read_text('utf-8')
        tree=ast.parse(original_source);fn=tree.body[0]
        loops=[n for n in fn.body if isinstance(n,ast.While) and ast.unparse(n.test)=='active_contraint']
        assert len(loops)==1
        loop=loops[0]
        pos=fn.body.index(loop)
        fn.body[pos:pos]=ast.parse('coal_contact_seen = set()').body
        extra=ast.parse('''
if _coal_contact_cycle_check(coal_contact_seen, neg, wc_to_impose, Fr_lstTmStp.time, timeStep, b106_contact_iteration,
                            None if b106_contact_iteration == 1 else w,
                            None if b106_contact_iteration == 1 else pf_k):
    return np.nan, np.nan, (np.nan, np.nan)
''').body
        # Immediately after the native iteration counter increment.
        loop.body[1:1]=extra
        # Retain the previous nonlinear contact solution as the next initial
        # guess. Only the guess changes; equations and final tolerances do not.
        matches=0
        for index,node in enumerate(loop.body):
            if isinstance(node,ast.If) and ast.unparse(node.test).startswith('sim_properties.elastohydrSolver'):
                for j,sub in enumerate(node.body):
                    if isinstance(sub,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='inter_itr_init' for t in sub.targets):
                        node.body[j:j]=ast.parse("""
if b106_contact_iteration > 1:
    guess = _coal_warm_contact_guess(guess, w, pf_k, Fr_lstTmStp, to_solve_k, neg, to_impose_k, sim_properties)
""").body
                        matches+=1
                        break
        if matches != 1:
            raise RuntimeError(f'Expected one contact warm-start insertion, found {matches}')
        path=self.output/'effective_ehl.py'
        path.write_text(ast.unparse(ast.fix_missing_locations(tree))+'\n',encoding='utf-8')
        namespace=core.__globals__
        assert '_coal_contact_cycle_check' not in namespace
        namespace['_coal_contact_cycle_check']=self.repeated
        namespace['_coal_warm_contact_guess']=warm_contact_guess
        local={};exec(compile(path.read_text('utf-8'),str(path),'exec'),namespace,local)
        transformed,count=_replacement_function(local['sol_sys_EHL'])
        assert count==1 and transformed.__code__.co_freevars==core.__code__.co_freevars
        self.core=core;self.previous=core.__code__;self.installed=transformed.__code__
        core.__code__=self.installed
        (self.output/'installation.json').write_text(json.dumps({
            'exact_contact_system_and_guess_cycle_rejected':True,'previous_nonlinear_solution_used_as_guess':True,'native_pressure_width_constraints_unchanged':True,
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2),encoding='utf-8')
        return self

    def uninstall(self):
        assert self.core.__code__ is self.installed
        self.core.__code__=self.previous
        del self.core.__globals__['_coal_contact_cycle_check']
        del self.core.__globals__['_coal_warm_contact_guess']
