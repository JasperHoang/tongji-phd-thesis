"""Exact persistence identity only; native numerical methods/fields are unchanged."""
from __future__ import annotations
import ast,copy,hashlib,inspect,json,math,textwrap
from pathlib import Path
import numpy as np

def schema_identity(schema):
    """Complete original schema includes dtype/shape/bytes hashes and all scalars."""
    return hashlib.sha256(json.dumps(schema,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def exact_time_key(value):
    value=float(value)
    if not math.isfinite(value):raise ValueError('Nonfinite accepted time')
    return value.hex()

def _without_time_quantization(original,kind):
    tree=ast.parse(textwrap.dedent(inspect.getsource(original)));count=0
    class Replace(ast.NodeTransformer):
        def visit_Compare(self,node):
            nonlocal count
            if kind=='append' and ast.unparse(node)=="abs(current - float(self.rows[-1]['time_s'])) <= 1e-09":
                count+=1
                return ast.parse("current == float(self.rows[-1]['time_s'])",mode='eval').body
            return self.generic_visit(node)
        def visit_BinOp(self,node):
            nonlocal count
            expected={'append':'current - 1e-09','archive':'time_s - 1e-09','output':'fr.time - 1e-09'}[kind]
            if ast.unparse(node)==expected:
                count+=1
                return copy.deepcopy(node.left)
            return self.generic_visit(node)
    tree=Replace().visit(tree)
    if count!={'append':3,'archive':1,'output':1}[kind]:
        raise RuntimeError('Unexpected native persistence identity logic: '+kind+': '+str(count))
    namespace=dict(original.__globals__)
    exec(compile(ast.fix_missing_locations(tree),'<v48-exact-persistence-'+kind+'>','exec'),namespace)
    return namespace[original.__name__]

def exact_history_class(base):
    append=_without_time_quantization(base.append,'append')
    archive=_without_time_quantization(base._archive_future_snapshots,'archive')
    class ExactHistory(base):
        _archive_future_snapshots=archive
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs);self.state_identities={};self.pending_identity=None
            self.persisted_keys=set();self.pending_withdrawn={};self.last_output_identity=None;self.last_record_identity=None
        def register_state(self,time_s,state_hash):
            key=exact_time_key(time_s)
            if not isinstance(state_hash,str) or len(state_hash)!=64:
                raise ValueError('Need complete schema identity')
            previous=self.state_identities.get(key)
            if previous is not None and previous!=state_hash:
                raise ValueError('Different complete states at the same exact absolute time')
            self.state_identities[key]=state_hash
        def bind_state(self,time_s,state_hash):
            self.pending_withdrawn={}
            if self.rows and float(time_s)<float(self.rows[-1]['time_s']):
                withdrawn={k:v for k,v in self.state_identities.items() if float.fromhex(k)>=float(time_s)}
                self.pending_withdrawn={k:v for k,v in withdrawn.items() if k in self.persisted_keys}
                for key in withdrawn:
                    del self.state_identities[key]
                    self.persisted_keys.discard(key)
            self.register_state(time_s,state_hash)
            self.pending_identity=(exact_time_key(time_s),state_hash)
        def _append_json(self,filename,record):
            if filename=='numerical_rollbacks.jsonl':
                record['discarded_state_identities']=dict(self.pending_withdrawn)
                record['previous_output_identity']=self.last_output_identity
            return super()._append_json(filename,record)
        def append(self,row):
            key=exact_time_key(row['time_s'])
            if self.pending_identity is None or self.pending_identity!=(key,self.state_identities.get(key)):
                raise ValueError('No exact full-state identity bound to current output row')
            self.pending_identity=None
            saved=append(self,row)
            if saved:
                self.last_record_identity=dict(branch_number=len(self.rollback_events),
                    previous_output_identity=self.last_output_identity,
                    discarded_state_identities=dict(self.pending_withdrawn))
                self.last_output_identity=dict(time_hex=key,state_identity_sha256=self.state_identities[key],
                    branch_number=len(self.rollback_events))
                self.persisted_keys.add(key)
            return saved
    return ExactHistory

class ExactPersistence:
    def __init__(self,native):self.native=native
    def install(self):
        self.original_history=self.native.AcceptedOutputHistory
        self.original_output=self.native.ExportController.output
        self.installed_history=exact_history_class(self.original_history)
        self.installed_output=_without_time_quantization(self.original_output,'output')
        self.native.AcceptedOutputHistory=self.installed_history
        self.native.ExportController.output=self.installed_output
        return self
    def uninstall(self):
        if self.native.AcceptedOutputHistory is not self.installed_history or self.native.ExportController.output is not self.installed_output:
            raise RuntimeError('Foreign persistence hook')
        self.native.AcceptedOutputHistory=self.original_history
        self.native.ExportController.output=self.original_output

def audit_index(run):
    """Bind each durable whole state to its raw time, NPZ, schema and array hashes."""
    run=Path(run);errors=[];checks=0;identities={};seen_files=set()
    previous=None;branch=0
    records=[json.loads(x) for x in (run/'capture/accepted_full_index.jsonl').read_text('utf-8').splitlines()]
    for row in records:
        checks+=1
        try:
            record=row['full_state'];path=Path(record['path']).resolve()
            path.relative_to((run/'capture/accepted_states').resolve())
            schema_path=path.with_name(path.stem+'_schema.json')
            if path in seen_files:raise ValueError('Duplicate durable full-state file')
            seen_files.add(path)
            schema=json.loads(schema_path.read_text('utf-8-sig'))
            if hashlib.sha256(path.read_bytes()).hexdigest()!=record['sha256']:raise ValueError('NPZ file digest mismatch')
            if hashlib.sha256(schema_path.read_bytes()).hexdigest()!=record['schema_sha256']:raise ValueError('Schema file digest mismatch')
            state_hash=schema_identity(schema);time_s=float.fromhex(schema['attributes']['time']['hex'])
            key=exact_time_key(time_s)
            if key!=row['time_hex'] or time_s!=float(row['time_s']):raise ValueError('Absolute time identity mismatch')
            if state_hash!=row['state_identity_sha256']:raise ValueError('Complete state identity mismatch')
            if row.get('previous_output_identity')!=previous:raise ValueError('Broken exact output-parent chain')
            withdrawn={}
            if previous is not None and time_s<float.fromhex(previous['time_hex']):
                branch+=1
                withdrawn={k:v for k,v in identities.items() if float.fromhex(k)>=time_s}
                for k in withdrawn:del identities[k]
            if row.get('branch_number')!=branch or row.get('discarded_state_identities')!=withdrawn:
                raise ValueError('Undeclared or inconsistent exact rollback lineage')
            if key in identities and identities[key]!=state_hash:raise ValueError('Same-time conflicting state in live branch')
            identities[key]=state_hash
            previous=dict(time_hex=key,state_identity_sha256=state_hash,branch_number=branch)
            with np.load(path,allow_pickle=False) as arrays:
                def visit(node):
                    if isinstance(node,dict):
                        if node.get('kind') in ('array','numpy_scalar'):
                            a=arrays[node['key']]
                            if a.dtype.str!=node['dtype'] or list(a.shape)!=node['shape'] or hashlib.sha256(a.tobytes()).hexdigest()!=node['sha256_bytes']:
                                raise ValueError('Full schema array identity mismatch')
                        else:
                            for value in node.values():visit(value)
                    elif isinstance(node,list):
                        for value in node:visit(value)
                visit(schema)
                if len(arrays.files)!=record['array_count']:raise ValueError('Array count mismatch')
        except Exception as error:
            errors.append(str(error))
    checks+=1
    if seen_files!=set(p.resolve() for p in (run/'capture/accepted_states').glob('output_*.npz')):
        errors.append('Index does not cover all persisted full states')
    if not records:errors.append('No exact full states')
    return dict(passed=not errors,check_count=checks,errors=errors,whole_states=len(records))

