"""Check group fitting inputs, native layout and full FFN admission."""
import unittest

import numpy as np

from lut8_g32_trial import importance, score
from lut8_pair import projection_layout


class GroupTrialTest(unittest.TestCase):
    def test_two_visits_share_training_weights(self):
        train = {"p": np.array([[[3., 0.], [0., 1.]]], dtype="f4")}
        np.testing.assert_allclose(importance(train, [(0, 3), (1, 27)]), [1.4, .6])
        np.testing.assert_allclose(importance(train, [(0, 3)]), [1.5, .5])
        with self.assertRaises(ValueError):
            importance({"p": train["p"]*0}, [(0, 3)])

    def test_up_extents_are_q4_only(self):
        size = 12288*12*144
        desc = dict(physical=3, kind="Q4_K", bytes=size, offset=9)
        layout = dict(visits=[[3, 3], [3, 27]], up=[desc])
        self.assertEqual(projection_layout(layout, size+9, "up"), {3: desc})
        for bad in (dict(kind="Q6_K", bytes=12288*12*210), dict(offset=-1),
                    dict(bytes=size-1), dict(offset=10)):
            with self.assertRaises(ValueError):
                projection_layout(dict(layout, up=[dict(desc, **bad)]), size+9, "up")

    def test_gate_scores_both_visits_and_keeps_test_out_of_selection(self):
        # Native predictions are low on both visits. The candidate regresses
        # on the second input until the second weight is corrected.
        x = np.array([[[1., 0.], [0., 1.]]], dtype="f4")
        groups = {s: {s: x.copy()} for s in ("select", "audit", "test")}
        teacher_up = np.ones((1, 2), dtype="f4")
        down = np.ones((1, 1), dtype="f4")
        weights = (teacher_up, teacher_up*.9, down, down)
        candidate = np.array([[1., .5]], dtype="f4")
        visits = [(0, 3), (1, 27)]
        ok, cases = score(groups, visits, weights, candidate)
        self.assertFalse(ok)
        self.assertEqual(len(cases), 6)
        self.assertEqual(cases[0]["mixed"], 0.)
        self.assertAlmostEqual(cases[1]["mixed"], .75)
        groups["test"]["test"][:] = [0., 1.]
        groups["audit"]["audit"][:] = [1., 0.]
        groups["select"]["select"][:] = [1., 0.]
        ok, cases = score(groups, visits, weights, candidate)
        self.assertTrue(ok)
        self.assertGreater(cases[-1]["mixed"], cases[-1]["base"])
        self.assertFalse(score(groups, visits, weights, weights[1])[0])

    def test_gate_uses_quantized_down_and_squared_relu(self):
        x = np.array([[[1., 0.]]], dtype="f4")
        groups = {s: {s: x} for s in ("select", "audit", "test")}
        up = np.array([[2., 0.], [-9., 0.]], dtype="f4")
        down = np.ones((1, 2), dtype="f4")
        weights = (up, up*.5, down, down*.5)
        ok, cases = score(groups, [(0, 7)], weights, up)
        self.assertTrue(ok)
        self.assertEqual((cases[0]["base"], cases[0]["mixed"]), (.875, .5))

    def test_minimum_gain_applies_to_every_selection_and_audit_visit(self):
        x = np.array([[[1., 0.], [0., 1.]]], dtype="f4")
        groups = {s: {s: x.copy()} for s in ("select", "audit", "test")}
        up = np.ones((1, 2), dtype="f4")
        down = np.ones((1, 1), dtype="f4")
        weights = (up, up*0, down, down)
        visits = [(0, 3), (1, 27)]
        candidate = np.array([[1., .5]], dtype="f4")

        def accepted(gain):
            return score(groups, visits, weights, candidate, min_ffn_gain=gain)[0]

        # The second visit reduces relative L2 from 1 to .75.
        self.assertTrue(accepted(.25))
        self.assertFalse(accepted(.251))
        groups["select"]["select"][0, 1] = [1., 0.]
        self.assertFalse(accepted(.251))
        groups["audit"]["audit"][0, 1] = [1., 0.]
        self.assertTrue(accepted(.251))  # The test split cannot veto.
        for invalid in (-.1, 1., float("nan")):
            with self.assertRaises(ValueError):
                accepted(invalid)


if __name__ == "__main__":
    unittest.main()
