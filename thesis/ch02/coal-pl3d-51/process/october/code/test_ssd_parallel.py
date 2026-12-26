from copy import deepcopy
import unittest
from ssd_parallel_assistant import eligible


class Tests(unittest.TestCase):
    def test_only_finished_previously_attempted_depth_is_eligible(self):
        c={'case_id':'z1965','injection_depth_m':1965.}
        row={'completed':False,'active_pids':[],'original_return_code':1,'state':'failed_or_exited'}
        old={'owned_attempts':{'z1965':[{'phase':'adopted'}]}}
        self.assertTrue(eligible(c,row,old,set()))
        self.assertFalse(eligible(c,row,{},set()))
        self.assertFalse(eligible(c,row,old,{1965.}))
        for change in ({'completed':True},{'active_pids':[123]},{'original_return_code':None},
                       {'state':'uncertain_process_identity'}):
            bad=deepcopy(row);bad.update(change)
            self.assertFalse(eligible(c,bad,old,set()))


if __name__=='__main__':unittest.main()
