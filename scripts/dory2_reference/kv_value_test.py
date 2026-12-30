import unittest

import numpy as np

from kv_residual import attention
from kv_value import probabilities, allocate, correction_map, load_recipe, load_profile, measure, profile_name, error_metrics, prefix_digest


class ValueProbeTests(unittest.TestCase):
    def test_causal_weights_and_shared_kv(self):
        rng = np.random.default_rng(119)
        q = rng.normal(size=(3, 24, 128)).astype('f')
        kv = rng.normal(size=(11, 2, 8, 128)).astype('e')
        a = probabilities(q, kv[:, 0])
        self.assertEqual(a.shape, (8, 9, 11))
        self.assertEqual(a[:, :3, 9:].max(), 0)
        np.testing.assert_allclose(a.sum(axis=-1), 1, atol=1e-14)
        expected = attention(q, kv).reshape(3, 8, 3, 128).transpose(1, 0, 2, 3)
        np.testing.assert_allclose((a @ kv[:, 1].transpose(1, 0, 2)).reshape(expected.shape),
                                   expected, atol=1e-13)

    def test_allocation_uses_weight_and_head_error(self):
        # A concentrated column is expensive to change even if its error
        # is no larger than that of another column.
        exposure = np.array([[0.001, 2.0], [1.0, 0.1]])
        delta_cost = np.ones_like(exposure)
        exact_gain = np.ones_like(exposure)
        mode = allocate(exposure, delta_cost, exact_gain, 0.5, 0.25)
        np.testing.assert_array_equal(mode, [[1, 2], [0, 1]])
        mode = allocate(exposure, delta_cost, exact_gain, 1., 0.)
        self.assertTrue(np.all(mode == 1))
        with self.assertRaises(ValueError):
            allocate(exposure, delta_cost, exact_gain, 0.9, 0.2)

    def test_corrected_error_matches_replay(self):
        rng = np.random.default_rng(120)
        kv = rng.normal(size=(20, 2, 8, 128)).astype('e')
        orig = kv[:10, 1].copy()
        p8 = (orig.astype('d') + 0.01*rng.normal(size=orig.shape)).astype('e')
        p4 = (orig.astype('d') + 0.10*rng.normal(size=orig.shape)).astype('e')
        q = rng.normal(size=(4, 24, 128)).astype('f')
        kv8 = kv.copy()
        kv8[:10, 1] = p8
        kv8[:10, 0] += np.float16(.05)
        a = probabilities(q, kv8[:, 0])[:, :, :10].copy()
        e = (attention(q, kv8)-attention(q, kv)).reshape(4, 8, 3, 128).transpose(1, 0, 2, 3).reshape(8, -1, 128)
        recipe = load_recipe('5,50,10,1')
        mode, ids, estimate = correction_map(a, e, orig, p8, p4, recipe)
        self.assertEqual(list(np.bincount(mode.ravel())), [32, 40, 8])
        self.assertEqual(ids.shape, (10, 8, 5))
        corrected = p4.copy()
        np.put_along_axis(corrected, ids, np.take_along_axis(orig, ids, axis=-1), axis=-1)
        kv8[:10, 1] = np.choose(mode[..., None], [p8, corrected, orig])
        measured = measure(q, kv, kv8)
        self.assertAlmostEqual(estimate, measured['sse'], places=11)
        self.assertGreater(measured['sse'], 0.0)
        self.assertEqual(measure(q, kv, kv)['sse'], 0.0)

    def test_prefix_digest_excludes_future_rows_and_checks_donor(self):
        kv = np.zeros((4096, 2, 1, 2), dtype='<f2')
        p8 = np.ones((2, 2, 1, 2), dtype='<f2')
        donor = np.zeros((2, 1, 2), dtype='<f2')
        key = prefix_digest(kv, p8, donor)
        kv[4080:] = 10.
        self.assertEqual(key, prefix_digest(kv, p8, donor))
        kv[4079] = 1.
        self.assertNotEqual(key, prefix_digest(kv, p8, donor))
        kv[4079] = 0.
        self.assertNotEqual(key, prefix_digest(kv, p8, donor + 1))
        self.assertNotEqual(key, prefix_digest(kv, p8 + 1, donor))

    def test_step_regression_survives_aggregate_pass(self):
        baseline = np.array([100., 1.])
        candidate = np.array([81., 4.])
        layer, steps = error_metrics(candidate, baseline)
        self.assertLess(layer, 1.)
        self.assertEqual(steps, [0.9, 2.])
        with self.assertRaises(ValueError):
            error_metrics(candidate, np.zeros_like(baseline))
        with self.assertRaises(ValueError):
            error_metrics(candidate, baseline[:1])

    def test_profile(self):
        uniform = load_profile('4,8,2,1')
        self.assertEqual(len(uniform), 3)
        self.assertEqual(profile_name(uniform), 'n4d8e2s1')
        mixed = load_profile('4,8,2,1/4,25,4,1/4,40,4,1,8')
        self.assertEqual(mixed[2].ridge, 8)
        self.assertEqual(profile_name(mixed), 'n4d8e2s1_n4d25e4s1_n4d40e4s1r8')
        with self.assertRaises(ValueError):
            load_profile('4,8,2,1/4,25,4,1')

    def test_invalid_recipe(self):
        for text in ['4,50', '24,90,5,1', '4,55,50,1', '4,0,0,1', '4,50,-2,1', '4,40,5,-1', '4,40,5,1,-1']:
            with self.subTest(text=text), self.assertRaises(ValueError):
                load_recipe(text)


if __name__ == '__main__':
    unittest.main()
