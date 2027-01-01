import unittest

from k6_joint_audit import mode_digest
from k6_signed_transfer import check_trace, summarize


def fixture():
    ref = dict(id='x', prompt_sha256='abc', ids=[3, 4, 5, 6, 7])
    choice = dict(top=[3, 4, 5], runner=[8] * 3, dense=[2.] * 3, seed=[1.] * 3,
                  singles=[[2.] * 3], winner=1, proposal=1)
    early = dict(ref, page_modes=[[4, 6]])
    signed = dict(ref, page_modes=[[6, 4]], signed_choice=choice, ids=[3, 4, 5, 8, 9])
    trace = dict(id='x', prompt_sha256='abc', top=ref['ids'].copy(), runner=[8] * 5, dense=[2.] * 5,
                 choice=choice, early=dict(map_sha256=mode_digest(early['page_modes']),
                                           gaps=[1., 1., 1., 2., 2.], predicted=ref['ids'].copy()),
                 signed=dict(map_sha256=mode_digest(signed['page_modes']),
                             gaps=[2., 2., 2., -1., 2.], predicted=[3, 4, 5, 8, 7]))
    return trace, ref, early, signed


class SignedTransferTest(unittest.TestCase):
    def test_transfer_excludes_calibration_and_uses_fixed_history_after_fork(self):
        r = summarize([check_trace(*fixture())])
        self.assertEqual(r['fitted']['prompt_sse'], {'better': 1})
        self.assertEqual(r['later']['prompt_sse'], {'worse': 1})
        self.assertEqual(r['later']['decisions'], 2)
        self.assertEqual(r['later']['top1_vs_dense'], {'lost': 1, 'both_match': 1})

    def test_reject_changed_history_map_or_gap(self):
        for defect in ('trajectory', 'digest', 'gap', 'free', 'numerical'):
            trace, ref, early, signed = fixture()
            if defect == 'trajectory':
                trace['top'][-1] = 10
            elif defect == 'digest':
                trace['early']['map_sha256'] = 'other'
            elif defect == 'gap':
                trace['signed']['gaps'][0] = 1.
            elif defect == 'free':
                signed['ids'][3] = 6
            else:
                trace['signed']['gaps'][-1] = float('nan')
            with self.subTest(defect=defect), self.assertRaises(ValueError):
                check_trace(trace, ref, early, signed)

    def test_no_credit_after_eos_and_no_duplicate_prompts(self):
        t, *_ = fixture()
        for field in ('dense', 'top'):
            t[field] = t[field][:2]
        for a in ('early', 'signed'):
            for field in ('gaps', 'predicted'):
                t[a][field] = t[a][field][:2]
        self.assertIsNone(summarize([t])['later']['rmse']['signed'])
        with self.assertRaises(ValueError):
            summarize([t, t])
