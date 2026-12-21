"""Controls for the offline torso and elbow experiment."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from qwen_image21_scene_torso import (
    Torso,
    ambiguity,
    anchor,
    candidates,
    cases,
    fixtures,
    geometry,
    logits_for,
    refine,
    statistics,
)


class TorsoSpec(unittest.TestCase):
    def test_template_excludes_test_frames_and_unclear_arms(self):
        subjects, train, test = fixtures()
        for key in test:
            del subjects[key]
        for key in train:
            for a in subjects[key]["arms"]:
                if not a["clear"]:
                    a.pop("shoulder")
        np.testing.assert_array_equal(geometry(subjects, train), [28, -33, 3])

    def test_stable_softmax_ignores_remote_runner_up_and_clips_to_grid(self):
        x = np.full(256, -1000.0)
        x[0] = x[-1] = 1000
        x[1] = 1000
        np.testing.assert_allclose(anchor(x), [11.5, 5.5])
        x[5] = np.nan
        with self.assertRaises(ValueError):
            anchor(x)
        np.testing.assert_equal(candidates([10, 20], [28, -33, 3]), [[0, 0], [38, 0]])

    def test_shoulder_selection_and_elbow_correction_keep_wrist(self):
        old = np.array(
            [[[50.0, 40], [80, 60], [40, 80]], [[100, 100], [81, 60], [50, 90]]]
        )
        clicks = [[50, 100], [130, 110]]
        params = [28, -33, 3]
        s = candidates([80, 93], params)
        before = old.copy()
        pts = refine(clicks, old, s, params[2])
        np.testing.assert_array_equal(pts[:, 1], s)
        np.testing.assert_array_equal(pts[:, 2], old[:, 2])
        np.testing.assert_allclose(
            pts[0, 0], 0.75 * np.array([51, 83]) + 0.25 * old[0, 0]
        )
        np.testing.assert_array_equal(old, before)
        reflected = lambda v: np.array([191, 0]) + np.asarray(v) * [-1, 1]
        mirror = refine(
            reflected(clicks), reflected(old), reflected(s)[::-1], params[2]
        )
        np.testing.assert_allclose(mirror[1], reflected(pts[1]))
        # The first click was tied, so reflection still prefers image-left.
        np.testing.assert_array_equal(mirror[0, 1], reflected(s)[1])

    def test_both_chains_requires_all_four_hits_on_same_frame(self):
        arms = [
            dict(
                index=i,
                palm=[x, 140],
                elbow=[x, 120],
                shoulder=[x, 80],
                wrist=None,
                reference="none",
            )
            for i, x in enumerate((50, 110))
        ]
        row = dict(id="ninja22_example", arms=arms)
        points = np.array(
            [[a["elbow"], a["shoulder"], a["palm"]] for a, _, _ in cases(arms)]
        )
        points[0, 1, 0] += 13
        m = statistics([row], [points])
        self.assertEqual(m["center"]["both"], 1)
        self.assertEqual(m["center"]["both_chains"], 0)
        self.assertEqual(m["center"]["joint"], 1)
        points[0, 1, 0] -= 1
        self.assertEqual(statistics([row], [points])["center"]["both_chains"], 1)

    def test_ambiguity_probe_does_not_replace_the_displayed_prediction(self):
        arms = [
            dict(index=i, palm=[x, 130], elbow=[x, 100], shoulder=[x, 70],
                 wrist=None, reference="none")
            for i, x in enumerate((64, 132))
        ]
        row = dict(id="ninja22_example", arms=arms)
        old = np.array(
            [[a["elbow"], a["shoulder"], a["palm"]] for a, _, _ in cases(arms)]
        )
        old[0, 1, 0] = 90
        new = old.copy()
        new[0, 0] = arms[1]["elbow"]
        new[0, 1] = arms[1]["shoulder"]
        snapshot = new.copy()
        probe = ambiguity([row], [old], [new], [[96, 100]])
        self.assertEqual((probe["flagged"], probe["caught"], probe["selection_misses"]),
                         (1, 1, 1))
        self.assertEqual(probe["fallback"]["both"], 1)
        self.assertEqual(statistics([row], [new])["center"]["both"], 0)
        np.testing.assert_array_equal(new, snapshot)

    def test_shape_compatible_dilation_mixup_and_nonfinite_export(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            name = folder / "torso-17.qtb"
            weights = (
                torch.nn.utils.parameters_to_vector(Torso().parameters())
                .detach()
                .numpy()
            )
            params = np.array([28, -33, 3], "<f4")
            name.write_bytes(b"QTB1" + weights.tobytes() + params.tobytes())
            with self.assertRaises(ValueError):
                logits_for(folder, torch.zeros(1, 64, 16, 16), 17, params, 3)
            weights[0] = np.nan
            name.write_bytes(b"QTB3" + weights.tobytes() + params.tobytes())
            with self.assertRaises(ValueError):
                logits_for(folder, torch.zeros(1, 64, 16, 16), 17, params, 3)
