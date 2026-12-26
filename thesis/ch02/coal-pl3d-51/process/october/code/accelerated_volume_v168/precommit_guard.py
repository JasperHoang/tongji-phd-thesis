"""Run the unchanged output admissibility block before native commit/retry.

This changes only when an already-forbidden candidate is rejected. All original
physics and the original AcceptedSupplyGuard.output remain installed unchanged.
Every rejection archives complete old/candidate state and the actual certificate.
"""
from functools import wraps
from pathlib import Path
import ast,copy,hashlib,importlib,json,math,time

GUARD_SHA='5a0237cc8c64aea36c71fb7a1875543842a6f3a7d00c39d9b4ecb6f81b5529d4'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def exact_output_validation(accepted_module):
    """Extract the unmodified nonseed checks, never call output or append history."""
    source=Path(accepted_module.__file__)
    if sha(source)!=GUARD_SHA:raise RuntimeError('Unreviewed accepted-output guard source')
    tree=ast.parse(source.read_text('utf-8'))
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='AcceptedSupplyGuard')
    install=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='install')
    checked=next(n for n in ast.walk(install) if isinstance(n,ast.FunctionDef) and n.name=='checked')
    conditional=next(n for n in checked.body if isinstance(n,ast.If) and ast.unparse(n.test)=='seed')
    key=checked.body[0]
    assert ast.unparse(key)=='key = state_key(fr.time, fr.w, fr.pFluid)'
    checks=copy.deepcopy(conditional.orelse)
    messages={n.exc.args[0].value for n in ast.walk(conditional) if isinstance(n,ast.Raise)
        and isinstance(n.exc,ast.Call) and isinstance(n.exc.func,ast.Name) and n.exc.func.id=='RuntimeError'}
    assert len(messages)==6
    body=[copy.deepcopy(key),*checks,ast.Return(value=ast.Name(id='certificate',ctx=ast.Load()))]
    fn=ast.FunctionDef(name='validate_original_output',args=ast.arguments(posonlyargs=[],
        args=[ast.arg(arg='observer'),ast.arg(arg='fr')],kwonlyargs=[],kw_defaults=[],defaults=[]),
        body=body,decorator_list=[])
    rebuilt=ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[]))
    assert ast.dump(ast.Module(body=checks,type_ignores=[]),include_attributes=False)==ast.dump(
        ast.Module(body=conditional.orelse,type_ignores=[]),include_attributes=False)
    namespace=dict(vars(accepted_module));exec(compile(rebuilt,'<unchanged-output-checks-before-commit>','exec'),namespace)
    return namespace['validate_original_output'],messages

def schema_identity(frozen):
    # The original full-state serializer already binds every array's bytes,
    # shape/dtype and every scalar/attribute in this pickle-free schema.
    return hashlib.sha256(json.dumps(frozen[1],sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

class PrecommitOutputGuard:
    def __init__(self,accepted,accepted_module,serializer,output):
        self.accepted=accepted;self.guard_module=accepted_module;self.serializer=serializer
        self.validate,self.rejection_messages=exact_output_validation(accepted_module)
        self.output=Path(output);self.output.mkdir(parents=True,exist_ok=False)
        self.module=None;self.calls=0;self.rejections=0;self.passed=0
        self.full_freeze_calls=0;self.full_freeze_wall_s=0.;self.rejection_archive_wall_s=0.
        (self.output/'scope.json').write_text(json.dumps(dict(original_guard_path=str(accepted_module.__file__),
            original_guard_sha256=GUARD_SHA,nonseed_validation_AST_unchanged=True,
            original_output_guard_remains_installed=True,failed_status=5,physical_thresholds_changed=False,
            installation_order='after GlobalizedFront, before ActualAttemptLimit/UniqueRetries/AdaptiveStart/CouplingCertificate'),indent=2),'utf-8')

    def freeze(self,state):
        start=time.perf_counter()
        try:return self.serializer.freeze_object(state)
        finally:self.full_freeze_calls+=1;self.full_freeze_wall_s+=time.perf_counter()-start

    def wrap(self,original):
        @wraps(original)
        def checked(*args,**kwargs):
            old=args[0] if args else kwargs['Frac']
            before=self.freeze(old);identity=schema_identity(before)
            self.calls+=1
            result=original(*args,**kwargs) # exactly one original native attempt
            after=self.freeze(old)
            if schema_identity(after)!=identity:
                # No restoring/pretending rollback of a mutated old physical state.
                d=self.output/f'old_mutation_{self.calls:06d}';d.mkdir()
                self.serializer.save_state(d,'old_before',before);self.serializer.save_state(d,'old_after',after)
                raise RuntimeError('Original attempt changed the full old state; cannot safely retry')
            if result[0]!=1:return result
            candidate=result[1]
            if candidate is None or not math.isfinite(float(candidate.time)) or candidate.time<=old.time:
                raise RuntimeError('Unexpected successful-attempt candidate ABI')
            try:
                self.validate(self.accepted,candidate)
            except RuntimeError as error:
                if str(error) not in self.rejection_messages:raise
                self.rejections+=1;d=self.output/f'rejected_{self.rejections:06d}';d.mkdir()
                archive_start=time.perf_counter()
                candidate_before=self.freeze(candidate)
                key=self.guard_module.state_key(candidate.time,candidate.w,candidate.pFluid)
                certificate=dict(self.accepted.supply.certificates.get(key,{}))
                saved_old=self.serializer.save_state(d,'old',before)
                saved_candidate=self.serializer.save_state(d,'candidate',candidate_before)
                saved_cert=self.serializer.save_state(d,'actual_supply_certificate',self.freeze(certificate))
                if schema_identity(self.freeze(candidate))!=schema_identity(candidate_before):
                    raise RuntimeError('Rejected candidate mutated during evidence capture')
                if schema_identity(self.freeze(old))!=identity:
                    raise RuntimeError('Old state mutated during rejection capture')
                event=dict(attempt_call=self.calls,old_time_s=float(old.time),candidate_time_s=float(candidate.time),
                    actual_dt_s=float(candidate.time-old.time),original_returned_status=int(result[0]),
                    returned_status=5,candidate_returned_to_controller=False,reason=str(error),
                    original_guard_sha256=GUARD_SHA,old_full_identity=identity,
                    old_state_unchanged=True,candidate_arrays_modified=False,output_or_history_called=False,
                    old_full_state=saved_old,rejected_full_state=saved_candidate,actual_supply_certificate=saved_cert)
                (d/'rejection.json').write_text(json.dumps(event,ensure_ascii=False,indent=2,allow_nan=False),'utf-8')
                with (self.output/'rejections.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(event,ensure_ascii=False,allow_nan=False)+'\n')
                self.rejection_archive_wall_s+=time.perf_counter()-archive_start
                # Same failed status as the existing nonnegative pressure guard.
                # Native retry sees the failure before output/self.fracture/queue.
                return 5,None
            self.passed+=1
            return result # exact successful original tuple and candidate object
        return checked

    def install(self,module=None):
        if self.module is not None:raise RuntimeError('Precommit guard already installed')
        self.module=module or importlib.import_module('pyfrac.controller')
        self.original=self.module.attempt_time_step;self.installed=self.wrap(self.original)
        self.module.attempt_time_step=self.installed;return self

    def uninstall(self):
        if self.module is None:return
        if self.module.attempt_time_step is not self.installed:raise RuntimeError('Foreign precommit wrapper')
        self.module.attempt_time_step=self.original;self.module=None
        (self.output/'report.json').write_text(json.dumps(dict(calls=self.calls,rejections=self.rejections,
            original_guard_passes=self.passed,hook_restored=True,thresholds_changed=False,original_output_guard_retained=True,
            full_freeze_calls=self.full_freeze_calls,full_freeze_wall_s=self.full_freeze_wall_s,
            rejection_archive_wall_s_including_rejection_freezes=self.rejection_archive_wall_s),indent=2),'utf-8')
