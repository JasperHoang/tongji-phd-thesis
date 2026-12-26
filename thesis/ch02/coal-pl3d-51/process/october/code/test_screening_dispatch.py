"""Admission checks for bounded smaller-step retries, without running a solver."""
import json
from pathlib import Path
import shutil
import unittest
from uuid import uuid4

import dispatch_healthy_first as dispatch


class ScreeningAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.parent=dispatch.ROOT/'verification/screening_test_temp'
        self.parent.mkdir(exist_ok=True)
        self.root=self.parent/uuid4().hex;self.root.mkdir()
        self.source=self.root/'source';self.source.mkdir()
        self.checkpoint=self.source/'checkpoint.npz'
        self.checkpoint.write_bytes(b'fixed checkpoint fixture')
        self.output=self.root/'probe';self.output.mkdir()
        self.record={'output':str(self.output)}
        self.job={'source':str(self.source),'checkpoint':'checkpoint.npz'}
        self.report={
            'passed_one_step':True,'returned_status':1,'sources_unchanged':True,
            'checks':{key:True for key in dispatch.REQUIRED_CHECKS},
            'native_control':False,'wet_face_discretization':True,
            'source':str(self.source),'checkpoint':str(self.checkpoint),
            'requested_dt_s':.5,'actual_dt_s':.5,
            'source_sha256':{str(self.checkpoint):dispatch.sha(self.checkpoint)}}

    def tearDown(self):
        assert self.root.resolve().parent==self.parent.resolve()
        shutil.rmtree(self.root)

    def write(self):
        (self.output/'report.json').write_text(json.dumps(self.report),'utf-8')

    def admitted(self):
        self.write()
        return dispatch.screening_passed(self.record,self.job)

    def test_original_and_smaller_steps_require_same_checks(self):
        for dt in dispatch.SCREENING_DTS:
            with self.subTest(dt=dt):
                self.report.update(requested_dt_s=dt,actual_dt_s=dt)
                self.assertTrue(self.admitted())

    def test_unsupported_steps_rejected(self):
        for dt in (0.,-.1,.25,1.):
            with self.subTest(dt=dt):
                self.report.update(requested_dt_s=dt,actual_dt_s=dt)
                self.assertFalse(self.admitted())

    def test_each_of_nine_checks_is_required(self):
        for name in dispatch.REQUIRED_CHECKS:
            with self.subTest(check=name):
                self.report['checks']={key:True for key in dispatch.REQUIRED_CHECKS}
                self.report['checks'][name]=False
                self.assertFalse(self.admitted())
                del self.report['checks'][name]
                self.assertFalse(self.admitted())

    def test_checkpoint_identity_and_hash_are_bound(self):
        self.assertTrue(self.admitted())
        self.job['checkpoint']='different.npz'
        self.assertFalse(self.admitted())
        self.job['checkpoint']='checkpoint.npz'
        self.checkpoint.write_bytes(b'changed checkpoint')
        self.assertFalse(self.admitted())

    def test_actual_duration_must_match(self):
        self.report['actual_dt_s']=.1
        self.assertFalse(self.admitted())

    def test_numerical_mode_must_match(self):
        self.report['native_control']=True
        self.assertFalse(self.admitted())
        self.report['native_control']=False
        self.report['wet_face_discretization']=False
        self.assertFalse(self.admitted())

    def test_only_bounded_numerical_failures_retry(self):
        for status in (3,5,15):
            self.report.update(returned_status=status,passed_one_step=False)
            for dt,expected in ((.5,.1),(.1,.02),(.02,None)):
                with self.subTest(status=status,dt=dt):
                    self.report['requested_dt_s']=dt;self.write()
                    self.assertEqual(dispatch.next_screening_dt(self.record),expected)
        self.report.update(returned_status=1,requested_dt_s=.5);self.write()
        self.assertIsNone(dispatch.next_screening_dt(self.record))
        self.report.update(returned_status=15,sources_unchanged=False);self.write()
        self.assertIsNone(dispatch.next_screening_dt(self.record))


if __name__=='__main__':
    unittest.main()
