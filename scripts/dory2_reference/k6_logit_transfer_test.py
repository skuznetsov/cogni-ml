import unittest

from k6_joint_audit import mode_digest
from k6_logit_transfer import EARLY, LATE, LOGIT, match, summarize


def fixture(case='a'):
    # The calibration row dominates the raw sum and favors the early map,
    # while all later decisions favor the late map.
    rows = [{EARLY: [x] * 9, LATE: [y] * 9} for x, y in ((0, 100), (7, 4), (8, 1))]
    probe = dict(id=case, prompt_sha256=case, held_out=rows, held_out_ids=[2, 5, 7],
                 masks={EARLY: mode_digest([[4, 6]]), LATE: mode_digest([[6, 4]])})
    early = dict(ids=[2, 9, 7], page_modes=[[4, 6]], prompt_sha256=case)
    late = dict(ids=[2, 5, 7], page_modes=[[6, 4]], prompt_sha256=case)
    choice = dict(token=12, winner=EARLY, top=2, runner=3, dense_margin=0.5,
                  early_margin=0.4, late_margin=1.0)
    arms = {'fp16': dict(ids=[2, 5, 7], prompt_sha256=case), EARLY: early, LATE: late,
            LOGIT: dict(early, logit_choice=choice)}
    return probe, arms


class LogitTransferTest(unittest.TestCase):
    def test_calibration_is_excluded_from_transfer(self):
        result = summarize([match(*fixture())])
        self.assertEqual(result['later_decisions'], 2)
        self.assertEqual(result['later_sse'], {EARLY: 135, LATE: 45, LOGIT: 135})
        self.assertAlmostEqual(result['calibration_mae'][LOGIT], .1)
        self.assertEqual(result['first_fork'], {'other_matches': 1})
        self.assertEqual(result['after_calibration_fork'], {'other_matches': 1})

    def test_reject_truncated_trajectory_and_exclude_calibration_fork(self):
        probe, arms = fixture()
        arms[LATE]['ids'] = [2]
        with self.assertRaisesRegex(ValueError, 'truncated'):
            match(probe, arms)
        probe, arms = fixture()
        arms[LATE]['ids'][0] = 8
        result = summarize([match(probe, arms)])
        self.assertEqual(result['first_fork'], {'selected_matches': 1})
        self.assertEqual(result['after_calibration_fork'], {})
        self.assertEqual(result['calibration_forks'], 1)

    def test_no_credit_for_a_later_reconvergence_or_two_wrong_tokens(self):
        probe, arms = fixture()
        arms[LATE]['ids'][1] = 8
        self.assertEqual(summarize([match(probe, arms)])['first_fork'], {'both_differ': 1})
        probe, arms = fixture()
        arms['fp16']['ids'][0] = probe['held_out_ids'][0] = 1
        arms[LOGIT]['logit_choice']['top'] = 1
        self.assertEqual(summarize([match(probe, arms)])['first_fork'], {'both_differ': 1})

    def test_reject_stale_maps_history_and_winner(self):
        for change in ('late', 'early', 'digest', 'history', 'output', 'top'):
            probe, arms = fixture()
            if change == 'late':
                arms[LATE]['page_modes'] = [[4, 6]]
            elif change == 'early':
                arms[EARLY]['page_modes'] = [[6, 4]]
            elif change == 'digest':
                arms['fp16']['prompt_sha256'] = 'stale'
            elif change == 'history':
                arms['fp16']['ids'][2] = 8
            elif change == 'top':
                arms[LOGIT]['logit_choice']['top'] = 9
            else:
                arms[LOGIT]['ids'] = arms[LATE]['ids']
            with self.subTest(change=change), self.assertRaises(ValueError):
                match(probe, arms)

    def test_distinct_cohorts_and_no_later_steps(self):
        probe, arms = fixture()
        probe['held_out'] = probe['held_out'][:1]
        probe['held_out_ids'] = [2]
        row = match(probe, arms)
        self.assertEqual(summarize([row])['later_decisions'], 0)
        self.assertIsNone(summarize([row])['later_sse'])
        for dup in (row, dict(row, id='b'), dict(row, prompt_sha256='b')):
            with self.assertRaises(ValueError):
                summarize([row, dup])
        with self.assertRaises(ValueError):
            summarize([])
