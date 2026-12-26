"""CPU checks for LUT8 fitting, packing, and the full FFN objective."""
import tempfile
from pathlib import Path
import unittest

import numpy as np

import lut8_fit as lut


class Lut8FitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.library = lut.build_helper(Path(cls.temp.name) / "lut8.dylib")
        cls.lib = lut._library(str(cls.library))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        rng = np.random.default_rng(47)
        self.up = rng.normal(0, .12, (64, 64)).astype("f4")
        self.down = rng.normal(0, .1, (32, 64)).astype("f4")
        self.downq = self.down + rng.normal(0, .003, self.down.shape).astype("f4")
        self.x = rng.normal(0, 1, (2, 7, 64)).astype("f4")

    def test_packing_matches_independent_decoder(self):
        table = lut._half_table(np.tile([[.125, .75]], (256, 1)))
        idx = np.array([0, 255, 4, 31], dtype="u1")
        codes = np.arange(128, dtype="u1") % 16
        blob = lut.pack(table, idx, codes)
        self.assertEqual(len(blob), 1024+4+64)
        self.assertEqual(blob[1024:1028], bytes(idx))
        self.assertEqual(blob[1028:1060], bytes((i | (i << 4)) for i in range(16))*2)
        decoded = lut.unpack(blob, (2, 64))
        np.testing.assert_array_equal(decoded, (codes.astype("f4")*.125-.75).reshape(2, 64))
        with self.assertRaises(ValueError):
            lut.unpack(blob[:-1], (2, 64))

    def test_encode_chooses_minimum_weighted_error(self):
        rng = np.random.default_rng(11)
        table = lut._half_table(np.column_stack((rng.uniform(.03, .25, 256),
                                                 rng.uniform(-.1, 1.5, 256))))
        w = self.up[:2].copy()
        s = rng.uniform(.01, 3, w.shape).astype("f4")
        idx, codes = lut._encode(w, s, table, self.lib)
        for g, (z, weight) in enumerate(zip(w.reshape(-1, 32), s.reshape(-1, 32))):
            d, m = table[:, 0, None], table[:, 1, None]
            q = np.clip(np.rint((z[None, :]+m)/d), 0, 15)
            error = np.sum(weight[None, :]*(q*d-m-z[None, :])**2, axis=1)
            picked = idx[g]
            self.assertLessEqual(float(error[picked]), float(error.min()) + 1e-6)
            np.testing.assert_array_equal(codes.reshape(-1, 32)[g], q[picked])

    def test_gradient_matches_full_output_loss(self):
        objective = lut._Objective(self.up, self.down, self.downq, self.x, None)
        rng = np.random.default_rng(12)
        w = self.up + rng.normal(0, .02, self.up.shape).astype("f4")
        d = rng.normal(0, .1, self.up.shape).astype("f4")
        def eval_w(weight):
            pre = np.stack([x @ weight.T for x in self.x])
            loss, residual = objective.evaluate(pre)
            return float(loss.mean()), pre, residual
        _, pre, residual = eval_w(w)
        g = objective.gradient(pre, residual)
        eps = .001
        measured = (eval_w(w+eps*d)[0]-eval_w(w-eps*d)[0])/(2*eps)
        predicted = 2*float(np.sum(g*d))
        self.assertAlmostEqual(measured, predicted, delta=max(1e-5, abs(predicted)*.01))

    def test_fit_is_deterministic_and_objective_is_checked(self):
        args = (self.up, self.down, self.downq, self.x, np.ones(64, dtype="f4"))
        settings = dict(library=self.library, table_steps=3, reassign_steps=1)
        packed, ev = lut.fit(*args, **settings)
        again, ev2 = lut.fit(*args, **settings)
        self.assertEqual(packed, again)
        self.assertEqual(ev, ev2)
        self.assertEqual(len(ev["final_relative_l2_by_visit"]), 2)
        self.assertTrue(np.all(np.array(ev["final_relative_l2_by_visit"])
                               <= ev["initial_relative_l2_by_visit"]))
        self.assertEqual(len(packed), 1024+self.up.size//32*17)
        decoded = lut.unpack(packed, self.up.shape)
        obj = lut._Objective(self.up, self.down, self.downq, self.x, args[-1])
        losses, _ = obj.evaluate(np.stack([x @ decoded.T for x in self.x]))
        np.testing.assert_allclose(np.sqrt(losses), ev["final_relative_l2_by_visit"], rtol=2e-5)
        self.assertTrue(np.isfinite(decoded).all())
        self.assertTrue((args[-1] == 1).all())

    def test_invalid_inputs_are_rejected(self):
        for args in [(self.up, self.down, self.downq, self.x[..., :32]),
                     (self.up, self.down, self.downq[:, :-1], self.x),
                     (self.up, self.down, self.downq, self.x * np.nan)]:
            with self.assertRaises(ValueError):
                lut.fit(*args, library=self.library)


if __name__ == "__main__":
    unittest.main()
