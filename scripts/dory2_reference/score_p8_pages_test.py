import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from score_p8_pages import (calibration_page_plans, page_policy, projected_k_metrics,
                            projected_k_reference_sse, read_logits)


class PagePolicyTest(unittest.TestCase):
    def test_calibration_masks_future_keys_and_normalizes_over_hot_rows(self):
        q = np.zeros((2, 24, 128))
        q[0, 2, 0] = q[1, 3, 1] = 1
        keys = np.zeros((66, 8, 128))
        compact = keys[:64].copy()
        compact[1, 0, 0] = 2
        compact[32, 1, 1] = 1.5
        # A future hot key would erase the first query's gain if it leaked.
        keys[65, 0, 0] = 1000
        wide = keys[:64].copy()
        self.assertEqual(calibration_page_plans(q, keys, compact, wide, [], 1), ([0], [0]))
        # A visible hot key changes only the probability-weighted winner.
        keys[64, 0, 0] = np.sqrt(128.)*np.log(65.)
        self.assertEqual(calibration_page_plans(q, keys, compact, wide, [], 1), ([0], [1]))
        self.assertEqual(calibration_page_plans(q, keys, compact, wide, [0], 1), ([0], [0]))
        for fixed in ([0, 0], [-1], [2], [0, 1]):
            with self.assertRaises(ValueError):
                calibration_page_plans(q, keys, compact, wide, fixed, 1)
        with self.assertRaises(ValueError):
            calibration_page_plans(q, keys[:65], compact, wide, [], 1)
        compact[0, 0, 0] = 1
        with self.assertRaisesRegex(ValueError, 'sink'):
            calibration_page_plans(q, keys, compact, wide, [], 1)
        compact[0, 0, 0] = -0.
        with self.assertRaisesRegex(ValueError, 'sink'):
            calibration_page_plans(q, keys, compact, wide, [], 1)

    def test_calibration_breaks_ties_by_page_and_skips_nonpositive_gain(self):
        q = np.zeros((1, 24, 128))
        q[0, 23, 7] = 1.
        keys = np.zeros((129, 8, 128))
        base = keys[:128].copy()
        wide = base.copy()
        base[[1, 33, 65], 7, 7] = 1.
        wide[65, 7, 7] = 2.  # Wide can be worse than Compact.
        self.assertEqual(calibration_page_plans(q, keys, base, wide, [], 1), ([0], [0]))
        self.assertEqual(calibration_page_plans(q, keys, base, wide, [], 4), ([0, 1], [0, 1]))

    def test_legacy_and_query_free_controls(self):
        self.assertEqual(page_policy('pages0', dict(query_rows=8)), 0)
        self.assertEqual(page_policy('uniform10', dict(query_rows=8)), 10)
        self.assertEqual(page_policy('pages0', dict(query_rows=0, reconstruction_percent=0)), 0)
        pure = dict(query_rows=0, reconstruction_percent=100, stratified=False)
        self.assertEqual(page_policy('hybrid10x100', pure), 10)
        with self.assertRaisesRegex(ValueError, 'calibration'):
            page_policy('hybrid10x100', dict(pure, query_rows=8))

    def test_projected_key_policy_is_bound_to_capture_and_weight(self):
        info = dict(query_rows=8, reconstruction_percent=0, key_ranking='SquaredProbability')
        self.assertEqual(page_policy('mass10', info), 10)
        self.assertEqual(page_policy('mass0', dict(info, query_rows=0)), 0)
        self.assertEqual(page_policy('projected10', dict(info, key_ranking='Raw')), 10)
        for mode, wrong in (
            ('mass10', dict(query_rows=8)), ('mass10', dict(info, query_rows=0)),
            ('mass10', dict(info, query_weighted=True)), ('mass10', dict(info, stratified=True)),
            ('mass10', dict(info, reconstruction_percent=50)), ('mass10', dict(info, key_ranking='Raw')),
            ('mass0', info), ('projected10', info), ('pages10', info), ('mass101', info),
        ):
            with self.subTest(mode=mode, wrong=wrong), self.assertRaises(ValueError):
                page_policy(mode, wrong)

    def test_share_and_spatial_policy_are_bound_to_mode(self):
        info = dict(query_rows=8, reconstruction_percent=50, stratified=True)
        self.assertEqual(page_policy('spread10x50', info), 10)
        for invalid in ('hybrid10x50', 'spread10x51', 'spread101x50', 'spread10x0',
                        'spread10x101', 'query10x0', 'query101x50', 'query10x101',
                        'spread10', 'pages10', 'spread10x50junk'):
            with self.subTest(mode=invalid), self.assertRaises(ValueError):
                page_policy(invalid, info)

    def test_query_weighted_policy_requires_query_metadata_and_rows(self):
        info = dict(query_rows=8, reconstruction_percent=50, stratified=False,
                    query_weighted=True)
        self.assertEqual(page_policy('query10x50', info), 10)
        full_reconstruction = dict(query_rows=8, reconstruction_percent=100,
                                   stratified=False, query_weighted=True)
        self.assertEqual(page_policy('query10x100', full_reconstruction), 10)
        zero_budget = dict(query_rows=0, reconstruction_percent=100,
                           stratified=False, query_weighted=True)
        self.assertEqual(page_policy('query0x100', zero_budget), 0)
        missing_flag = dict(info)
        del missing_flag['query_weighted']
        for mode, invalid in (
            ('query10x50', dict(info, query_weighted=False)),
            ('query10x50', missing_flag),
            ('query10x50', dict(info, query_rows=0)),
            ('query10x50', dict(info, stratified=True)),
            ('query10x100', dict(full_reconstruction, query_rows=0)),
        ):
            with self.subTest(info=invalid), self.assertRaises(ValueError):
                page_policy(mode, invalid)

    def test_legacy_modes_reject_query_weighting_but_accept_false(self):
        info = dict(query_rows=8, reconstruction_percent=50, stratified=False)
        self.assertEqual(page_policy('hybrid10x50', dict(info, query_weighted=False)), 10)
        with self.assertRaisesRegex(ValueError, 'query weighting'):
            page_policy('hybrid10x50', dict(info, query_weighted=True))

    def test_projected_k_metric_tracks_q_direction_and_ignores_sink(self):
        q = np.zeros((2, 24, 128), dtype=np.float32)
        q[:, 0, 0] = 1
        original = np.zeros((4, 8, 128), dtype=np.float16)
        original[1, 0, 0] = 2
        aligned = original.copy()
        aligned[1, 0, 0] = 1
        aligned_metrics = projected_k_metrics(q, original, aligned)
        self.assertEqual(aligned_metrics['projected_k_sse'], 2.0)
        self.assertEqual(aligned_metrics['original_qk_sse'], 8.0)
        self.assertEqual(aligned_metrics['projected_k_normalized_sse'], 0.25)

        orthogonal = original.copy()
        orthogonal[1, 0, 1] = 100
        self.assertEqual(projected_k_metrics(q, original, orthogonal)['projected_k_sse'], 0.0)

        sink_only = original.copy()
        sink_only[0, 0, 0] = 100
        sink_metrics = projected_k_metrics(q, original, sink_only)
        self.assertEqual(sink_metrics['original_qk_sse'], 8.0)
        self.assertEqual(sink_metrics['projected_k_sse'], 0.0)

    def test_projected_k_metric_uses_three_query_heads_per_kv_head(self):
        q = np.zeros((1, 24, 128), dtype=np.float32)
        q[0, 0, 0] = 1
        q[0, 3, 0] = 2
        original = np.zeros((2, 8, 128), dtype=np.float16)
        original[1, 0, 0] = 3
        original[1, 1, 0] = 5
        candidate = original.copy()
        candidate[1, 1, 0] = 6
        metrics = projected_k_metrics(q, original, candidate)
        self.assertEqual(metrics['original_qk_sse'], 109.0)
        self.assertEqual(metrics['projected_k_sse'], 4.0)
        self.assertAlmostEqual(metrics['projected_k_normalized_sse'], 4 / 109)

    def test_projected_k_metric_handles_zero_energy(self):
        q = np.zeros((1, 24, 128), dtype=np.float32)
        original = np.zeros((2, 8, 128), dtype=np.float16)
        candidate = original.copy()
        candidate[1, 2, 4] = 1
        metrics = projected_k_metrics(q, original, candidate)
        self.assertEqual(metrics['original_qk_sse'], 0.0)
        self.assertEqual(metrics['projected_k_sse'], 0.0)
        self.assertEqual(metrics['projected_k_normalized_sse'], 0.0)

        q[0, 0, 0] = 1
        candidate[1, 0, 0] = 1
        with self.assertRaisesRegex(ValueError, 'zero original QK energy'):
            projected_k_metrics(q, original, candidate)

    def test_projected_k_crosses_blocks_and_preserves_coordinate_cancellation(self):
        q = np.zeros((2, 24, 128), dtype=np.float32)
        q[0, 22, -2:] = (1, 1)
        q[1, 23, -2:] = (2, 2)
        original = np.zeros((130, 8, 128), dtype=np.float16)
        original[128:, 7, -2:] = (1, 2)
        candidate = original.copy()
        candidate[128, 7, -2:] = (3, 0)  # Same projection in both queries.
        candidate[129, 7, -2:] = (1, 1)
        energy = projected_k_reference_sse(q, original)
        self.assertEqual(energy, 90.0)
        metrics = projected_k_metrics(q, original, candidate, energy)
        self.assertEqual(metrics['projected_k_sse'], 5.0)
        self.assertAlmostEqual(metrics['projected_k_normalized_sse'], 5 / 90)

    def test_alternate_replay_is_bound_to_its_own_ids_and_payload(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            primary, alternate = b'first', b'second'
            (root/'logits.f32').write_bytes(primary)
            (root/'other.f32').write_bytes(alternate)
            info = dict(ids_sha256='main', logits_sha256=hashlib.sha256(primary).hexdigest(),
                        alternate_logits={'other': hashlib.sha256(alternate).hexdigest()})
            self.assertEqual(read_logits(root, info), primary)
            self.assertEqual(read_logits(root, info, 'other'), alternate)
            for invalid in ('main', 'absent'):
                with self.assertRaisesRegex(ValueError, 'alternate suffix'):
                    read_logits(root, info, invalid)
            (root/'other.f32').write_bytes(primary)
            with self.assertRaisesRegex(ValueError, 'Checksum mismatch'):
                read_logits(root, info, 'other')


if __name__ == '__main__':
    unittest.main()
