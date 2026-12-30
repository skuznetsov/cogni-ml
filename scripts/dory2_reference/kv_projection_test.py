import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace

import numpy as np

from kv_layer_diff import distances, concentration
from kv_projection import budget, disjoint, p8_info, replace, summary
from kv_projection_logits import compare
from kv_projection_patch import correct
from kv_value import COLD, PREFIX, ROWS


class ProjectionTest(unittest.TestCase):
    def test_bytes_include_all_nine_hot_tails(self):
        self.assertEqual(budget(0), int(609.75 * 2**20))
        self.assertEqual(budget(0, copies=9), int(5199.75 * 2**20))
        self.assertEqual(budget(8*(2048**2*2+2048*4)), int(673.8125 * 2**20))
        self.assertEqual(budget(0, anchors=32)-budget(0), 2**20)

    def test_p8_accounting_requires_compact_donor_and_matching_provenance(self):
        with TemporaryDirectory() as tmp:
            src = SimpleNamespace(path=Path(tmp)/'captures'/'example', ids='prompt',
                                  meta={'artifacts_sha256': {f'slot{i}.kv': str(i) for i in range(9)}})
            folder = Path(tmp)/'p8'/'example'
            folder.mkdir(parents=True)
            widths = {f'slot{i}.kv': 160 if i == 0 else 144 for i in range(9)}
            meta = dict(ids_used_sha256=src.ids, cold=COLD, record_bytes=widths,
                        wide_records=COLD*16, source_sha256=src.meta['artifacts_sha256'])
            path = folder/'metadata.json'
            path.write_text(json.dumps(meta))
            self.assertEqual(p8_info(src)[2], [160]+[144]*8)
            for changes in [dict(ids_used_sha256='stale'), dict(wide_records=0),
                            dict(source_sha256={**meta['source_sha256'], 'slot2.kv': 'bad'}),
                            dict(record_bytes={**widths, 'slot8.kv': 160}, wide_records=COLD*32)]:
                path.write_text(json.dumps({**meta, **changes}))
                with self.assertRaises(ValueError):
                    p8_info(src)

    def test_no_renamed_test_prompt(self):
        a, b, c = [SimpleNamespace(ids=i) for i in 'abc']
        disjoint([[a], [b], [c]])
        for splits in ([[a], [b], [a]], [[a], [], [c]]):
            with self.assertRaises(ValueError):
                disjoint(splits)

    def test_directed_differences(self):
        x = np.arange(12).reshape(4, 3)
        stats = distances(np.stack((x, -2*x)))
        np.testing.assert_allclose(stats['relative_l2'], [[0, 3], [1.5, 0]])
        np.testing.assert_allclose(stats['centered_cosine'], [[1, -1], [-1, 1]])
        delta = np.zeros((100, 2, 128))
        delta[5, :, 7] = 10.
        rec = concentration(delta)
        self.assertEqual(rec['rank90'], 1)
        self.assertAlmostEqual(rec['top1pct_token_fraction'], 1.)

    def test_replace_preserves_other_side_and_hot_rows(self):
        kv = np.zeros((ROWS, 2, 4), dtype='f')
        cold = np.ones_like(kv[:COLD])
        new = replace(kv, cold, anchor=32, side=1)
        self.assertEqual(new.sum(), (COLD-32)*4)
        self.assertTrue(np.all(new[32:COLD, 1] == 1.))
        self.assertFalse(kv.any())

    def test_earlier_queries_can_recover_disjoint_cold_keys(self):
        kv = np.zeros((PREFIX, 2, 8, 128), '<f2')
        cold = np.zeros_like(kv[:COLD])
        for h in range(8):
            kv[100+h, 0, h, 0] = 100
            kv[100+h, 1, h, 0] = h+1
            cold[500+h, 0, h, 0] = 100
        q = np.ones((2, 24, 128), '<f4')
        recovered, indices = correct(kv, cold, q)
        np.testing.assert_array_equal(recovered, kv[:COLD])
        self.assertTrue(all(100+h in i and 500+h in i for h, i in enumerate(indices)))
        with self.assertRaises(ValueError):
            correct(kv[:-1], cold, q)

    def test_pooling_is_weighted_by_attention_energy(self):
        rows = {'prompt': {0: dict(energy=1., sse=dict(p8=.25, arm=1.)),
                           1: dict(energy=24., sse=dict(p8=1., arm=0.))}}
        result = summary(rows, [0, 1])['arm']
        self.assertEqual(result['at_most_p8'], 1)
        self.assertAlmostEqual(result['relative_l2'], .2)
        self.assertEqual(result['worst'], 1.)

    def test_kl_and_known_labels(self):
        x = np.array([[0., 1.], [2., 0.]])
        same = compare(x, x+1000, [1])
        np.testing.assert_allclose(same['kl_nats'], 0.)
        flipped = compare(x, x[:, ::-1], [1])
        self.assertEqual(flipped['top1_match'], [False, False])
        self.assertAlmostEqual(flipped['delta_nll_nats'][0], 1.)
        self.assertGreater(min(flipped['kl_nats']), 0.)

    def test_delayed_swap_scores_only_post_swap_logits_and_labels(self):
        base = np.array([[0., 1.], [1., 0.], [0., 5.], [3., 1.]], '<f4')
        trial = base.copy()
        trial[2:] = trial[2:, ::-1]
        labels = [0, 0, 1]
        result = compare(base, trial, labels, delay=2)
        self.assertEqual(result, compare(base[2:], trial[2:], [1]))
        self.assertEqual(result['top1_match'], [False, False])
        self.assertAlmostEqual(result['delta_nll_nats'][0], 5.)
        last = base.copy()
        last[-1] = trial[-1]
        self.assertEqual(compare(base, last, labels, delay=3)['delta_nll_nats'], [])
        for delay in (-1, 4, True, 1.5):
            with self.assertRaises(ValueError):
                compare(base, base, labels, delay=delay)
        trial[0, 0] = -0.0
        with self.assertRaisesRegex(ValueError, 'calibration'):
            compare(base, trial, labels, delay=2)


if __name__ == '__main__':
    unittest.main()
