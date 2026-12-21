import unittest
import numpy as np
from hy_pivot_score import audit, continuity, summarize, weights


def pair(group="bar"):
    return [
        dict(
            id=str(i),
            key=str(i) if group == "bar" else "same",
            group=group,
            pair="near-01",
            grab=[100, 100],
            points=[[42, 100], [158, 100]],
            answer=i,
        )
        for i in (0, 1)
    ]


class ScoreSpec(unittest.TestCase):
    def test_margins_do_not_count_as_correct_switches(self):
        for scores, wins, both, direction in [
            ([[1, 2], [3, 2]], 2, 1, 1),
            ([[1, 3], [1, 2]], 1, 0, 1),
            ([[1, 1], [1, 1]], 0, 0, 0),
            ([[2, 1], [1, 2]], 0, 0, 0),
        ]:
            result = summarize(
                pair(), {str(i): dict(m=v) for i, v in enumerate(scores)}
            )["near"]["m"]
            self.assertEqual(
                (result["wins"], result["both"], result["direction"]),
                (wins, both, direction),
            )

    def test_identical_inputs_and_invalid_pairs(self):
        valid = pair("hidden")
        audit(valid, {"same": {}})
        with self.assertRaises(ValueError):
            audit(valid[:1], {"same": {}})
        valid[1]["grab"] = [90, 95]
        with self.assertRaises(ValueError):
            audit(valid, {"same": {}})
        visible = pair()
        visible[1]["key"] = "0"
        with self.assertRaises(ValueError):
            audit(visible, {"0": {}})
        with self.assertRaises(ValueError):
            summarize(pair(), {"0": {"m": [0, 1]}, "1": {"m": [0, np.nan]}})

    def test_bilinear_border_and_normalization(self):
        w = weights([[0, 0], [255, 255], [31.5, 31.5]])
        np.testing.assert_allclose(w.sum(1), 1)
        self.assertEqual((w[0, 0], w[1, -1]), (1, 1))
        np.testing.assert_allclose(w[2, [0, 1, 8, 9]], 0.25)
        with self.assertRaises(ValueError):
            weights([[0, -1]])
        # Compare Gram normalization with explicit interpolated vectors.
        vectors = np.random.default_rng(234).normal(size=(64, 7))
        p, f = [53, 74], [87, 192]
        v = weights(np.linspace(p, f, 5)) @ vectors
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        expected = -(v[:-1] * v[1:]).sum(1).mean()
        actual = continuity(vectors @ vectors.T, [p], [f], normalize=True)[0]
        self.assertAlmostEqual(actual, expected)
