"""Checks for palm-conditioned influence readout and held-out label isolation."""

import copy
import unittest

import numpy as np

from qwen_image21_scene_influence_readout import HARD, XY, fixtures, run


def synthetic(subjects, train, test):
    frames = []
    for ident in train + test:
        arms = [a for a in subjects[ident]["arms"] if a["clear"]]
        maps = []
        for arm in arms:
            source = int(np.argmin(((XY - arm["palm"]) ** 2).sum(1)))
            values = np.exp(-((XY - arm["elbow"]) ** 2).sum(1) / 400)
            values[source] = 100
            maps.append({"source": source, "values": values.tolist()})
        frames.append(
            {
                "id": ident,
                "arms": copy.deepcopy(arms),
                "maps": {"H11": maps, "H11_wrong_image": copy.deepcopy(maps)},
            }
        )
    return {"frames": frames}


class InfluenceReadoutSpec(unittest.TestCase):
    def test_fixture_counts_and_hard_keys(self):
        subjects, train, test = fixtures()
        self.assertEqual((len(train), len(test)), (7, 31))
        self.assertEqual(sum(a["clear"] for i in test for a in subjects[i]["arms"]), 47)
        self.assertTrue(set(HARD) <= set(test))
        self.assertFalse(set(train) & set(test))

    def test_synthetic_smoke_and_heldout_labels_do_not_change_predictions(self):
        subjects, train, test = fixtures()
        data = synthetic(subjects, train, test)
        result = run(data, (subjects, train, test))["H11"]
        for mode in ("geometry", "true", "shuffled", "wrong_image_same_coordinates"):
            self.assertEqual(result[mode]["heldout"]["elbow"]["n"], 47)
            self.assertEqual(set(result[mode]["frames"]), set(HARD))
            self.assertIn("error_px", result[mode]["frames"][HARD[0]]["arms"][0])
        self.assertEqual(result["true"]["heldout"]["elbow"]["within_12"], 47)
        changed = copy.deepcopy(subjects)
        changed_data = copy.deepcopy(data)
        by_id = {f["id"]: f for f in changed_data["frames"]}
        for ident in test:
            clear = [a for a in changed[ident]["arms"] if a["clear"]]
            for arm, supplied in zip(clear, by_id[ident]["arms"]):
                for joint in ("elbow", "shoulder"):
                    arm[joint] = [0, 0]
                    supplied[joint] = [0, 0]
        second = run(changed_data, (changed, train, test))["H11"]
        for mode in result:
            for ident in HARD:
                first_arms = result[mode]["frames"][ident]["arms"]
                second_arms = second[mode]["frames"][ident]["arms"]
                self.assertEqual(
                    [a["predicted"] for a in first_arms],
                    [a["predicted"] for a in second_arms],
                )


if __name__ == "__main__":
    unittest.main()
