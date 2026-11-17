"""Preserve current worker and recover the previous exact hash from the known patch."""
from pathlib import Path
import hashlib
import sys
ROOT=Path(__file__).resolve().parent
dest=ROOT/'evidence/worker_versions';dest.mkdir(exist_ok=True)
b=(ROOT/'compute_job.py').read_bytes();h=hashlib.sha256(b).hexdigest();(dest/(h+'.py')).write_bytes(b)
expected='647268586fa333a1a47271227c1e9cfdddc4d0e81ee24603b3b97c27e6d2e166'
if (dest/(expected+'.py')).exists():
    assert hashlib.sha256((dest/(expected+'.py')).read_bytes()).hexdigest()==expected
    print('Current and previous hash-matched workers are archived.');sys.exit(0)
t=b.decode().replace('\r\n','\n')
blocks=["""if os.environ.get('DSS_SHIFTED_LINEAR') == '1':
    import shifted_linear
    shifted_linear.install()
""","""    stamp['shifted_linear']=os.environ.get('DSS_SHIFTED_LINEAR')=='1'
    if stamp['shifted_linear']:stamp['shifted_adapter_sha256']=sha(ROOT/'shifted_linear.py')
""","""                if stamp['shifted_linear']:prog['shifted_solver_counts']=shifted_linear.COUNTS
""","""    if stamp['shifted_linear']:row['shifted_solver_counts']=shifted_linear.COUNTS
"""]
for block in blocks:
    assert t.count(block)==1
    t=t.replace(block,'')
for candidate in [t.encode(),t.replace('\n','\r\n').encode()]:
    if hashlib.sha256(candidate).hexdigest()==expected:
        (dest/(expected+'.py')).write_bytes(candidate)
        print('Preserved current and exactly hash-matched previous worker versions.');break
else:raise RuntimeError('Previous worker bytes did not match; no recovered file written')
