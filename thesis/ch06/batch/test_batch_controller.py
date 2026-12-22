"""Check preserved retries, process ownership, and locked-report behavior."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import batch_manager_resumable as manager


class ControllerChecks(unittest.TestCase):
    def test_retry_keeps_old_attempt_and_uses_new_directory_number(self):
        case=dict(case_id='case',status='failed',output_directory='first',pid=123,
                  accepted_day=12,accepted_steps=6,error='failure',runtime_name='runtime')
        manager.archive_attempt(case)
        self.assertEqual(case['status'],'queued')
        self.assertEqual(case['attempts'][0]['accepted_day'],12)
        self.assertEqual(case['attempts'][0]['output_directory'],'first')
        self.assertNotIn('output_directory',case)
        self.assertEqual(len(case['attempts'])+1,2)

    def test_pid_not_belonging_to_recorded_case_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError,'not the recorded case'):
            manager.AttachedProcess(os.getpid(),Path('nonexistent_case_path'))

    def test_locked_report_does_not_stop_production(self):
        state={}
        with patch.object(manager,'write_status',side_effect=PermissionError('locked')), \
             patch.object(manager,'write_results') as results:
            manager.publish(state)
        self.assertIn('status_publish_error',state)
        results.assert_called_once_with(state)

    def test_unverified_case_has_no_published_production_volume(self):
        case=dict(case_id='case',status='running',contrast_MPa=0,angle_deg=0,
                  accepted_day=10,production_summary={'cumulative_produced_local_volume_m3_water_oil':[999,888]})
        with tempfile.TemporaryDirectory(prefix='v6_batch_check_') as folder:
            with patch.object(manager,'BATCH',Path(folder)):
                manager.write_results({'cases':[case]})
                text=(Path(folder)/'results_summary.csv').read_text(encoding='utf-8-sig')
                self.assertNotIn('999',text)
                self.assertNotIn('888',text)


if __name__=='__main__':
    unittest.main(verbosity=2)
