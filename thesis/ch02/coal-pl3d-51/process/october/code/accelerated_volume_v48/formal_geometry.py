"""Install precisely the v41 root function already exercised in the v48 probe."""
import hashlib,os,sys
from pathlib import Path
import interval_edge_front

class StrictRoots:
    def __init__(self,journal):self.journal=Path(journal)
    def install(self):
        self.module=sys.modules['incremental_edge_front']
        expected=Path(__file__).resolve().parents[1]/'ssd_v15/upstream_v11/incremental_edge_front.py'
        if Path(self.module.__file__).resolve()!=expected.resolve():
            raise RuntimeError('Unexpected native edge module')
        self.original=self.module.edge_roots;self.installed=interval_edge_front.edge_roots
        self.previous_env=os.environ.get('ROOT_CERTIFICATE_JOURNAL')
        os.environ['ROOT_CERTIFICATE_JOURNAL']=str(self.journal)
        self.module.edge_roots=self.installed
        return self
    def uninstall(self):
        if self.module.edge_roots is not self.installed:raise RuntimeError('Foreign strict-root hook')
        self.module.edge_roots=self.original
        if self.previous_env is None:os.environ.pop('ROOT_CERTIFICATE_JOURNAL',None)
        else:os.environ['ROOT_CERTIFICATE_JOURNAL']=self.previous_env

