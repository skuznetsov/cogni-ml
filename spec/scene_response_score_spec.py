import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from scene_response_score import cell_maps, score, summarize


def fixture(sign=1):
    h = w = 16
    y, x = np.indices((h, w))
    source = np.stack((x * 32.0, y * 32.0), axis=-1)
    mobile = np.zeros((h, w), bool)
    mobile[5:10, 5:10] = True
    neighbor = np.zeros_like(mobile)
    neighbor[11:14, 5:10] = True
    anchor = np.zeros_like(mobile)
    flow = np.zeros((h, w, 2))
    flow[mobile] = [-8, 0]  # Seesaw end moves against the drag.
    response = -flow * sign
    delta = np.zeros_like(source)
    delta[1, 1] = 1
    return dict(
        source=source,
        plus=source + response,
        minus=source - response,
        delta=delta,
        flow=flow,
        anchor=anchor,
        mobile=mobile,
        neighbor=neighbor,
        point=[48, 48],
        drag=[8, 0],
    )


class SceneResponseScoreSpec(unittest.TestCase):
    def test_reference_labels_select_but_cannot_change_response(self):
        inputs = fixture()
        parts = np.zeros_like(inputs["mobile"], dtype=int)
        parts[inputs["mobile"]] = 1
        parts[1, 1] = 2
        m = cell_maps(**inputs, parts=parts)
        self.assertEqual(summarize(m)["other_link"]["n"], 25)
        self.assertEqual(summarize(m)["far_opposed"]["gain"], 1)
        inputs["flow"] *= -1
        inverted = cell_maps(**inputs, parts=parts)
        np.testing.assert_array_equal(m["response_norm"], inverted["response_norm"])
        self.assertEqual(summarize(inverted)["other_link"]["gain"], -1)

    def test_signed_response(self):
        for sign in (1, 0, -1):
            with self.subTest(sign=sign):
                result = score(**fixture(sign))
                self.assertAlmostEqual(result["mobile_gain"], sign)
                self.assertEqual(result["mobile_signed_agreement"], float(sign == 1))
                self.assertEqual(result["mobile"]["n"], 25)
                self.assertEqual(result["neighbor"]["rms"], 0)
                self.assertAlmostEqual(result["opposed_to_drag"]["gain"], sign)
                self.assertAlmostEqual(result["far"]["gain"], sign)
                self.assertAlmostEqual(result["far"]["orthogonal_gain"], 0)
                if sign:
                    self.assertAlmostEqual(result["far"]["template_cosine"], sign)
                else:
                    self.assertIsNone(result["far"]["template_cosine"])

    def test_orthogonal_response_is_not_signed_motion(self):
        args = fixture(0)
        response = np.zeros_like(args["source"])
        response[..., 1][args["mobile"]] = -8
        args["plus"] += response
        args["minus"] -= response
        result = score(**args)
        self.assertAlmostEqual(result["mobile_gain"], 0)
        self.assertGreater(result["orthogonal_control"]["rms"], 0)
        self.assertAlmostEqual(abs(result["far"]["transverse_cosine"]), 1)
        self.assertAlmostEqual(result["far"]["template_cosine"], 0)

    def test_neighbor_leakage(self):
        args = fixture()
        args["plus"][args["neighbor"]] += 3
        args["minus"][args["neighbor"]] -= 3
        self.assertGreater(score(**args)["neighbor_response"]["rms"], 0)

    def test_flat_source_is_unscorable(self):
        args = fixture()
        args["source"][:] = 0
        result = score(**args)
        self.assertIsNone(result["mobile_gain"])
        self.assertEqual(result["mobile"]["n"], 0)

    def test_injected_cells_excluded_even_when_far(self):
        args = fixture()
        args["delta"][6, 6] = 1
        maps = cell_maps(**args)
        self.assertFalse(maps["remote"][6, 6])
        self.assertEqual(score(**args)["mobile"]["n"], 24)

    def test_invalid_inputs_fail_closed(self):
        args = fixture()
        args["plus"][0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            score(**args)
        args = fixture()
        args["delta"][:] = 0
        with self.assertRaises(ValueError):
            score(**args)
        args = fixture()
        args["neighbor"] |= args["mobile"]
        with self.assertRaises(ValueError):
            score(**args)


if __name__ == "__main__":
    unittest.main()
