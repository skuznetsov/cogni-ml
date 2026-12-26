"""Check a Q6_K replacement against the actual full FFN and both visits."""
import unittest

import numpy as np

from lut8_replace import evaluate, select, training_energy


class ReplaceTest(unittest.TestCase):
    def setUp(self):
        self.a = np.array([[1., -2.], [2., 0.]], dtype="f4")
        self.b = np.array([[-2., 1.]], dtype="f4")
        self.x = {("a", 24): self.a, ("a", 48): self.b,
                  ("b", 24): self.a, ("b", 48): self.b}
        self.expected = {"select": [("a", 24), ("a", 48)],
                         "audit": [("b", 24), ("b", 48)]}
        self.eye = np.eye(2, dtype="f4")

    def test_energy_includes_both_visits_after_squared_relu(self):
        np.testing.assert_allclose(training_energy([self.a, self.a[:, ::-1]], self.eye), [4.25, 4.25])
        with self.assertRaises(ValueError):
            training_energy([-self.eye], self.eye)

    def test_damping_keeps_mean_and_covers_rare_columns(self):
        energy = training_energy([self.eye[:1]], self.eye)
        np.testing.assert_array_equal(energy, [1., 0.])
        mixed = training_energy([self.eye[:1]], self.eye, half_damped=True)
        np.testing.assert_array_equal(mixed, [.75, .25])

    def test_native_up_is_constant_and_plain_q4_is_a_separate_control(self):
        # Scaling the deployed up by two multiplies the hidden state by four.
        s = evaluate(self.x, self.eye, 2*self.eye, self.eye, .3*self.eye,
                     .5*self.eye, .25*self.eye)
        for row in s.values():
            self.assertAlmostEqual(row["q6"], .2, places=6)
            self.assertAlmostEqual(row["q4"], 1.)
            self.assertAlmostEqual(row["hybrid"], 0.)
        self.assertTrue(select(s, self.expected))
        s["b", 48]["hybrid"] = .21
        self.assertFalse(select(s, self.expected))
        del s["b", 48]
        self.assertFalse(select(s, self.expected))

    def test_improving_q4_does_not_imply_beating_q6(self):
        s = evaluate(self.x, self.eye, self.eye, self.eye, self.eye,
                     2*self.eye, 1.05*self.eye)
        self.assertFalse(select(s, self.expected))
        for row in s.values():
            row["hybrid"] = row["q6"]
        self.assertFalse(select(s, self.expected))

    def test_invalid_reference_and_nonfinite_candidate(self):
        for d, h in [(0*self.eye, self.eye), (self.eye, np.full_like(self.eye, np.nan))]:
            with self.assertRaises(ValueError):
                evaluate(self.x, self.eye, self.eye, d, self.eye, self.eye, h)
