"""Rank complete paged decode windows without starting Metal."""
import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile

import compare_p8_decoders as comparison


def run_info():
    return dict(steps=128, warmup_steps=32, greedy=list(range(128)), timings=[
        dict(start_ns=i * 3_000_000_000, end_ns=i * 3_000_000_000 + ms * 10**6,
             tps=128_000 / ms) for i, ms in enumerate((1600, 1800, 2000), 1)])


class NativeKVTest(unittest.TestCase):
    def test_no_dense_fallback_or_missing_last_page(self):
        hot = 9 * (4208 - 3104) * 4096
        records = dict(context=4208, cold=3104, prefix=4112, wide_pages=[])
        for mode, packed in [('k6', 49 * 9 * 8 * 13824),
                             ('p8-tail', 1024 + 3104 * (7 * 2304 + 2 * 2560))]:
            info = dict(records, mode=mode, kv_bytes=hot + packed)
            comparison.check_candidate(info)
            for change in (dict(kv_bytes=4208 * 4096 * 9), dict(kv_bytes=hot + packed - 1),
                           dict(wide_pages=[[]] * 9), dict(cold=3103), dict(mode='fp16')):
                with self.subTest(mode=mode, change=change), self.assertRaises(ValueError):
                    comparison.check_candidate(dict(info, **change))

    def test_output_query_policy_requires_eight_query_rows(self):
        modes = [[16] + [6] * 11 + [4] * 52] * 9
        cold, prefix, context = 512, 1520, 1616
        hot = 9 * (context - cold) * 4096
        packed = 9 * (64 * 4 + 32768 + 11 * 13824 + 52 * 9728)
        info = dict(mode='k46-out', cold=cold, prefix=prefix, context=context,
                    kv_bytes=hot + packed, wide_pages=[], page_modes=modes, query_rows=8)
        comparison.check_candidate(info)
        for query_rows in (None, 0, 7, 9):
            with self.subTest(query_rows=query_rows), self.assertRaisesRegex(ValueError, 'query rows'):
                comparison.check_candidate(dict(info, query_rows=query_rows))

    def test_new_query_spans_and_first_page_routes_are_required(self):
        from k6_pages import cold_bytes

        normal = [16] + [6] * 11 + [4] * 52
        moved = [4] * 52 + [6] * 11 + [16]
        cold, prefix, context = 512, 1520, 1616
        hot = 9 * (context - cold) * 4096
        for mode, query_span, page_modes in (
                ('k46-first', 8, [normal] * 9),
                ('k46-joint', 8, [normal] * 9),
                ('k46-spread', prefix - cold, [moved] * 9),
                ('k46-first-spread', prefix - cold, [normal] * 9)):
            packed = cold_bytes(mode, cold, context, page_modes)
            info = dict(mode=mode, cold=cold, prefix=prefix, context=context,
                        kv_bytes=hot + packed, wide_pages=[], page_modes=page_modes,
                        query_rows=8, query_span=query_span)
            comparison.check_candidate(info)
            for bad_span in (None, 0, query_span - 1, query_span + 1):
                with self.subTest(mode=mode, query_span=bad_span), self.assertRaisesRegex(ValueError, 'query span'):
                    comparison.check_candidate(dict(info, query_span=bad_span))

        bad_first = [6] * 8 + [16] + [6] * 3 + [4] * 52
        invalid = dict(mode='k46-first', cold=cold, prefix=prefix, context=context,
                       kv_bytes=hot + cold_bytes('k46-first', cold, context, [normal] * 9),
                       wide_pages=[], page_modes=[bad_first] + [normal] * 8,
                       query_rows=8, query_span=8)
        with self.assertRaisesRegex(ValueError, 'first-page priority'):
            comparison.check_candidate(invalid)

    def test_split_policy_rejects_tie_capture_or_missing_proposal(self):
        from k6_pages import cold_bytes

        modes = [[16] + [6] * 11 + [4] * 52] * 9
        info = dict(mode='k46-split', cold=512, prefix=1520, context=1616,
                    kv_bytes=9 * 1104 * 4096 + cold_bytes('k46-split', 512, 1616, modes),
                    wide_pages=[], page_modes=modes, query_rows=8, query_span=8,
                    early_query_rows=8, early_query_span=8)
        comparison.check_candidate(info)
        for key in ('query_rows', 'query_span', 'early_query_rows', 'early_query_span'):
            for value in (None, 1000, 7, 8.0):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    comparison.check_candidate(dict(info, **{key: value}))

    def test_tie_policy_requires_both_fresh_query_spans_and_metadata(self):
        from k6_pages import cold_bytes

        modes = [[16] + [6] * 11 + [4] * 52] * 9
        cold, prefix, context = 512, 1520, 1616
        hot = 9 * (context - cold) * 4096
        info = dict(mode='k46-tie', cold=cold, prefix=prefix, context=context,
                    kv_bytes=hot + cold_bytes('k46-tie', cold, context, modes),
                    wide_pages=[], page_modes=modes, query_rows=8, query_span=8,
                    early_query_rows=8, early_query_span=prefix - cold - 8)
        comparison.check_candidate(info)
        for change in (dict(query_rows=7), dict(query_span=9), dict(early_query_rows=7),
                       dict(early_query_span=prefix - cold - 7), dict(early_query_span=None)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                comparison.check_candidate(dict(info, **change))
        for field in ('query_span', 'early_query_rows', 'early_query_span'):
            incomplete = dict(info)
            incomplete.pop(field)
            with self.subTest(missing=field), self.assertRaises(ValueError):
                comparison.check_candidate(incomplete)

        output = dict(info, mode='k46-out', early_query_rows=8, early_query_span=1000)
        with self.assertRaisesRegex(ValueError, 'Unexpected early query metadata'):
            comparison.check_candidate(output)

    def test_early_and_logit_modes_require_causal_spans_and_logit_record(self):
        from k6_pages import cold_bytes

        modes = [[16] + [6] * 11 + [4] * 52] * 9
        cold, prefix, context = 512, 1520, 1616
        hot = 9 * (context - cold) * 4096
        choice = dict(winner='k46-early', token=1001, top=42, runner=17,
                      dense_margin=1.0, early_margin=0.9, late_margin=1.2)
        for mode in ('k46-early', 'k46-logit'):
            info = dict(mode=mode, cold=cold, prefix=prefix, context=context,
                        kv_bytes=hot + cold_bytes(mode, cold, context, modes),
                        wide_pages=[], page_modes=modes, query_rows=8, query_span=8,
                        early_query_rows=8, early_query_span=8)
            if mode == 'k46-logit':
                info['logit_choice'] = choice
            comparison.check_candidate(info)
            for key in ('query_rows', 'query_span', 'early_query_rows', 'early_query_span'):
                with self.subTest(mode=mode, key=key), self.assertRaises(ValueError):
                    comparison.check_candidate(dict(info, **{key: 7}))
            if mode == 'k46-logit':
                for bad in (None, dict(choice, winner='k46-out'), dict(choice, token=131072)):
                    with self.subTest(choice=bad), self.assertRaises(ValueError):
                        comparison.check_candidate(dict(info, logit_choice=bad))
            else:
                with self.assertRaisesRegex(ValueError, 'Unexpected logit choice'):
                    comparison.check_candidate(dict(info, logit_choice=choice))


class TimingTest(unittest.TestCase):
    def test_real_clock_windows_cannot_be_swapped(self):
        def arm(start_ms):
            info = run_info()
            info['timings'] = [dict(start_ns=start_ms * 10**6, end_ns=(start_ms + 1600) * 10**6, tps=80)]
            samples = [dict(received_ms=start_ms + ms, elapsed_ns=100_000_000,
                            idle_ratio=0, freq_hz=1398,
                            dvfm_states=[dict(freq=1398, used_ns=100_000_000)])
                       for ms in range(100, 1601, 100)]
            return info, samples

        a, first = arm(1000)
        b, second = arm(9000)
        matched = comparison.paired_timing(a, b, first, second)
        self.assertEqual(matched['delta_percent'], 0)
        self.assertEqual(matched['paged']['best']['tps'], 80)
        self.assertIsNone(comparison.paired_timing(a, b, second, first)['delta_percent'])

    def test_best_complete_eligible_pass(self):
        clocks = [(1369.99, 14, .95, 99), (1370, 15, .70, 70), (1398, 17, .9, 99)]
        with patch('gpu_clock.summarize', side_effect=clocks) as summarize:
            result = comparison.rank_decode(run_info(), [])
        self.assertEqual((result['eligible'], result['total']), (2, 3))
        self.assertEqual(result['best']['rep'], 1)
        self.assertEqual(result['best']['mhz'], 1370)
        self.assertAlmostEqual(result['best']['tps'], 128 / 1.8)
        self.assertEqual(summarize.call_args_list[1].args[1:], (6000, 7800))

    def test_no_pair_for_missing_low_coverage_or_low_busy_samples(self):
        clocks = [None, (1398, 12, .699, 100), (1398, 15, .97, 69.9)]
        with patch('gpu_clock.summarize', side_effect=clocks * 2):
            pair = comparison.paired_timing(run_info(), run_info(), [], [])
        self.assertIsNone(pair['fp16']['best'])
        self.assertEqual(pair['paged']['eligible'], 0)
        self.assertIsNone(pair['delta_percent'])

    def test_signed_gaps_follow_dense_ids_even_after_a_reversal_or_tie(self):
        # A different winner outside the dense pair is handled by top-1 and KL.
        dense = comparison.np.array([[2., 1., 0.], [5., 5., 5.], [1., 2., 3.]])
        candidate = comparison.np.array([[1., 2., 0.], [4., 5., 8.], [9., 2., 3.]])
        self.assertEqual(comparison.dense_gap_errors(dense, candidate).tolist(), [2., 1., 0.])
        self.assertEqual(dense[0].tolist(), [2., 1., 0.])

    def test_logit_timing_uses_dense_first_token_and_excludes_calibration_row(self):
        prefix = 4080
        ids = list(range(prefix + 16))
        greedy = [42] + list(range(1, 16))
        ref = dict(mode='fp16', kv_bytes=4096 * 9 * 4096, prefix=prefix, context=4096,
                   steps=16, warmup_steps=32, greedy=greedy,
                   ids_sha256='same', prefill_sha256='prefill', first=42,
                   decoder='direct', sparse_layers=[])
        choice = dict(winner='k46-early', token=42, top=42, runner=17,
                      dense_margin=1.0, early_margin=0.9, late_margin=1.2)
        run = dict(ref, mode='k46-logit', kv_bytes=3 << 30, logit_choice=choice,
                   cold=3072, query_rows=8, query_span=8, early_query_rows=8,
                   early_query_span=8, page_modes=[], wide_pages=[], packed_sha256='p',
                   decoded_sha256='d', logits_sha256='l', alternate_logits=[],
                   final_logits_sha256='f')
        base_logits = comparison.np.arange(16, dtype=float)[:, None] + [[0.0, 1.0]]
        candidate_logits = base_logits + 10
        candidate_logits[0, 1] = -1000.0

        def metric_rows(base, candidate, labels):
            self.assertEqual(base[:, 0].tolist(), list(range(1, 16)))
            self.assertEqual(candidate[:, 0].tolist(), list(range(11, 26)))
            self.assertEqual(labels[0], prefix + 2)
            self.assertEqual(len(labels), 14)
            return dict(top1_match=[True] * len(base), kl_nats=[0.1] * len(base),
                        delta_nll_nats=[0.0] * len(labels))

        with tempfile.TemporaryDirectory() as tmp:
            ids_file = Path(tmp) / 'ids.txt'
            ids_file.write_text(','.join(map(str, ids)))
            with patch.object(comparison, 'load_run', side_effect=[(ref, base_logits),
                                                                    (run, candidate_logits)]), \
                    patch.object(comparison, 'check_candidate'), \
                    patch.object(comparison, 'compare', side_effect=metric_rows):
                result = comparison.score(ids_file, Path('fp16'), Path('logit'), [])
            self.assertEqual((result['rows'], result['label_rows'], result['top1_rows']),
                             (15, 14, 15))

            self.assertEqual(result['post_calibration']['margin_mae'], 0.0)
            self.assertAlmostEqual(result['post_calibration']['mean_kl_nats'], 0.1)
            wrong = dict(run, logit_choice=dict(choice, token=43))
            with patch.object(comparison, 'load_run', side_effect=[(ref, base_logits),
                                                                    (wrong, candidate_logits)]), \
                    patch.object(comparison, 'check_candidate'):
                with self.assertRaisesRegex(ValueError, 'prompt token'):
                    comparison.score(ids_file, Path('fp16'), Path('logit'), [])

            wrong_top = dict(run, logit_choice=dict(choice, top=43))
            with patch.object(comparison, 'load_run', side_effect=[(ref, base_logits),
                                                                    (wrong_top, candidate_logits)]), \
                    patch.object(comparison, 'check_candidate'):
                with self.assertRaisesRegex(ValueError, 'dense top token'):
                    comparison.score(ids_file, Path('fp16'), Path('logit'), [])

    def test_signed_timing_matches_three_dense_tokens_and_excludes_calibration(self):
        prefix = 4080
        ids = list(range(prefix + 16))
        greedy = [42, 11, 7] + list(range(3, 16))
        ref = dict(mode='fp16', kv_bytes=4096 * 9 * 4096, prefix=prefix, context=4096,
                   steps=16, warmup_steps=32, greedy=greedy,
                   ids_sha256='same', prefill_sha256='prefill', first=42,
                   decoder='direct', sparse_layers=[])
        choice = dict(inputs=greedy[:3], top=greedy[:3], runner=[17, 18, 19],
                      dense=[1.0, 1.0, 1.0], seed=[0.9, 0.9, 0.9],
                      singles=[[0.8, 0.9, 0.9]], combined=[], swaps=[[0, 8, 9]],
                      proposal=0, winner=0)
        run = dict(ref, mode='k46-signed', kv_bytes=3 << 30, signed_choice=choice,
                   cold=3072, query_rows=8, query_span=8,
                   early_query_rows=8, early_query_span=8,
                   page_modes=[[4] * 64 for _ in range(9)], wide_pages=[],
                   packed_sha256='p', decoded_sha256='d', logits_sha256='l',
                   alternate_logits=[], final_logits_sha256='f')
        base_logits = comparison.np.arange(16, dtype=float)[:, None] + [[0.0, 1.0]]
        candidate_logits = base_logits + 10
        candidate_logits[0, 1] = -1000.0
        candidate_logits[1, 0] = -1000.0
        candidate_logits[2, 1] = -1000.0

        def metric_rows(base, candidate, labels):
            self.assertEqual(base[:, 0].tolist(), list(range(3, 16)))
            self.assertEqual(candidate[:, 0].tolist(), list(range(13, 26)))
            self.assertEqual(labels[0], prefix + 4)
            self.assertEqual(len(labels), 12)
            return dict(top1_match=[True] * len(base), kl_nats=[0.1] * len(base),
                        delta_nll_nats=[0.0] * len(labels))

        with tempfile.TemporaryDirectory() as tmp:
            ids_file = Path(tmp) / 'ids.txt'
            ids_file.write_text(','.join(map(str, ids)))
            with patch.object(comparison, 'load_run', side_effect=[(ref, base_logits),
                                                                    (run, candidate_logits)]), \
                    patch.object(comparison, 'check_candidate'), \
                    patch.object(comparison, 'compare', side_effect=metric_rows):
                result = comparison.score(ids_file, Path('fp16'), Path('signed'), [])
            self.assertEqual((result['rows'], result['label_rows'], result['top1_rows']),
                             (13, 12, 13))
            self.assertEqual(result['post_calibration']['rows'], 13)
            self.assertEqual(result['post_calibration']['margin_mae'], 0.0)

            wrong_top = dict(run, signed_choice=dict(choice, top=[42, 11, 8]))
            with patch.object(comparison, 'load_run', side_effect=[(ref, base_logits),
                                                                    (wrong_top, candidate_logits)]), \
                    patch.object(comparison, 'check_candidate'):
                with self.assertRaisesRegex(ValueError, 'dense tokens'):
                    comparison.score(ids_file, Path('fp16'), Path('signed'), [])

    def test_one_eligible_arm_keeps_its_result_without_a_delta(self):
        clocks = [(1320, 16, .91, 98)] * 3 + [None, (1372, 15, .9, 95), None]
        with patch('gpu_clock.summarize', side_effect=clocks):
            pair = comparison.paired_timing(run_info(), run_info(), [], [])
        self.assertIsNone(pair['fp16']['best'])
        self.assertEqual(pair['paged']['best']['rep'], 1)
        self.assertIsNone(pair['delta_percent'])

    def test_mismatched_history_or_warmup_is_not_a_speed_pair(self):
        with patch('gpu_clock.summarize', return_value=(1398, 16, .91, 98)):
            a, b = run_info(), run_info()
            b['timings'] = b['timings'][2:]
            self.assertAlmostEqual(comparison.paired_timing(a, b, [], [])['delta_percent'], -20)
            b['greedy'][-1] += 1
            self.assertIsNone(comparison.paired_timing(a, b, [], [])['delta_percent'])
            b['warmup_steps'] = 0
            with self.assertRaisesRegex(ValueError, 'warmup_steps'):
                comparison.paired_timing(a, b, [], [])

    def test_output_policy_keeps_trajectory_speed_gate(self):
        with patch('gpu_clock.summarize', return_value=(1398, 16, .91, 98)):
            ref, run = run_info(), run_info()
            run['greedy'][-1] += 1
            self.assertIsNone(comparison.paired_timing(ref, run, [], [])['delta_percent'])

    def test_reject_bad_wall_time_even_in_an_excluded_pass(self):
        for change in (dict(tps=800), dict(start_ns=4_500_000_000), dict(end_ns=100)):
            info = run_info()
            info['timings'][1].update(change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'timing'):
                comparison.rank_decode(info, [])
