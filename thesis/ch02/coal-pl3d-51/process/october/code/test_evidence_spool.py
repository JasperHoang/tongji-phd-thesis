"""Verify SSD diagnostic transfer byte for byte without touching a solver."""
import json
from pathlib import Path
import tempfile
import unittest

from ssd_v15.evidence_spool import EvidenceSpool, digest


class SpoolTest(unittest.TestCase):
    def test_binary_journal_and_existing_final_preserved(self):
        root=Path(__file__).resolve().parents[1]/'verification'
        with tempfile.TemporaryDirectory(dir=root,prefix='ssd_spool_test_') as directory:
            final=Path(directory)/'evidence'
            spool=EvidenceSpool(final)
            sentinel=final/'original.txt';sentinel.write_text('existing original',encoding='utf-8')
            assert spool.stage.drive.lower()=='c:'
            (spool.stage/'nested').mkdir()
            (spool.stage/'nested/binary.bin').write_bytes(bytes(range(256))*16)
            (spool.stage/'journal.jsonl').write_text('你好\n'+''.join('entry %s\n'%i for i in range(100)),encoding='utf-8')
            spool.sync()
            receipt=json.loads((final/'ssd_spool_sync.json').read_text('utf-8'))
            self.assertTrue(receipt['passed'])
            self.assertEqual(receipt['file_count'],2)
            for row in receipt['files']:
                self.assertEqual(digest(final/row['file']),row['sha256'])
                self.assertEqual(digest(spool.stage/row['file']),row['sha256'])
            self.assertEqual(sentinel.read_text('utf-8'),'existing original')
            spool.sync() # Idempotent finish; never delete either evidence copy.
            self.assertTrue(spool.stage.exists())


if __name__=='__main__':
    unittest.main()
