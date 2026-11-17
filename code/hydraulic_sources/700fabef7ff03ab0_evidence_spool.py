"""Keep high-frequency diagnostic writes on SSD and verify their final mirror.

No solver arrays, result snapshots, configurations or native log streams are
redirected. The original G: evidence tree is populated after all observers stop.
An interrupted run retains both its SSD evidence and a durable mapping on G:.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import time
import uuid

SSD_ROOT = Path(r'C:\Users\CJHoang\.codex\visualizations\2026\11\10\01a1c56b-294a-7561-a7b0-2c8699e01506\B106_120s_evidence_spool')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda:source.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


class EvidenceSpool:
    def __init__(self, final):
        self.final = Path(final).resolve()
        self.final.mkdir(parents=True, exist_ok=True)
        identity = hashlib.sha256(str(self.final).encode('utf-8')).hexdigest()[:12]
        self.stage = SSD_ROOT/(identity+'_'+uuid.uuid4().hex[:12])
        self.stage.mkdir(parents=True, exist_ok=False)
        self.synced = False
        self.mapping = {'version':1,'created_utc':datetime.now(timezone.utc).isoformat(),
            'SSD_stage':str(self.stage),'final_diagnostics':str(self.final),
            'diagnostics_only':True,'scientific_outputs_redirected':False,
            'simulation_arrays_modified':False,'evidence_discarded':False,
            'sync_finished':False}
        self._write_mapping()

    def _write_mapping(self):
        path = self.final/'ssd_spool.json'
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.mapping,ensure_ascii=False,indent=2),encoding='utf-8')
        tmp.replace(path)

    def sync(self):
        if self.synced:
            return
        started = time.perf_counter()
        rows = []
        # Call only after component uninstall: no observer is still writing.
        for source in sorted(self.stage.rglob('*')):
            if not source.is_file():
                continue
            relative = source.relative_to(self.stage)
            target = self.final/relative
            target.parent.mkdir(parents=True,exist_ok=True)
            # This workspace has long Chinese paths. Keep the temporary basename
            # short so the diagnostic's existing long filename is not extended.
            temporary = target.parent/('.cp-'+uuid.uuid4().hex[:12])
            before = digest(source)
            shutil.copyfile(source,temporary)
            if digest(temporary)!=before or digest(source)!=before:
                raise RuntimeError('SSD diagnostic copy verification failed: '+str(relative))
            temporary.replace(target)
            rows.append({'file':relative.as_posix(),'bytes':source.stat().st_size,'sha256':before})
        receipt={'passed':True,'all_files_copied_and_sha256_verified':True,
                 'file_count':len(rows),'bytes':sum(r['bytes'] for r in rows),
                 'copy_wall_s':time.perf_counter()-started,'files':rows,
                 'SSD_stage_retained':True,'scientific_outputs_redirected':False}
        (self.final/'ssd_spool_sync.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
        self.mapping.update(sync_finished=True,synced_utc=datetime.now(timezone.utc).isoformat())
        self._write_mapping()
        self.synced=True
