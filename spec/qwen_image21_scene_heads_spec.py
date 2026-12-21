"""Offline Qwen association and localization controls, no weights required."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from qwen_image21_scene_heads import (
    HARD,
    XY,
    attention,
    basis,
    choose,
    compare,
    features,
    link_scores,
    localize,
    paired_maps,
    relative_edges,
    requests,
    selection,
    strict_hits,
    validate_capture,
)
from qwen_image21_scene_influence import prepare


class HeadProbeSpec(unittest.TestCase):
    def test_prefix_normalizes_even_when_all_keys_equal(self):
        # Dropping a single text row must change the probability of each image key.
        q = np.ones((3, 2, 128), np.float32)
        p = np.exp(attention(q, q, q[:2]))
        self.assertEqual(p.shape, (2, 3, 3))
        np.testing.assert_allclose(p, 0.2, atol=1e-6)
        self.assertFalse(np.allclose(p, np.exp(attention(q, q, q[:1]))))
        q[0, 1, 0] = 10
        self.assertGreater(
            attention(q, q, q[:1])[1, 0, 0], attention(q, q, q[:1])[1, 0, 1]
        )

    def test_short_prefix_fails_before_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "requests").mkdir()
            (root / "taps").mkdir()
            log = []
            for k, ident in enumerate(("primary", "control")):
                r = dict(id=ident, noise_number=1)
                (root / f"requests/{ident}.json").write_text(json.dumps([r]))
                log.append(
                    json.dumps(
                        dict(
                            **r,
                            ms=2,
                            prefix_rows=2,
                            prefix_cache_hit=True,
                            duplicate_checked=k == 0,
                        )
                    )
                )
                for b in (3, 6):
                    np.zeros((2, 4096), np.float32).tofile(
                        root / f"taps/{ident}.layer{b}.prefix.f32"
                    )
            (root / "capture.jsonl").write_text("\n".join(log))
            self.assertEqual(validate_capture(root, root)[0], {"primary": "control"})
            np.zeros(4096, np.float32).tofile(root / "taps/primary.layer3.prefix.f32")
            with self.assertRaisesRegex(ValueError, "bad capture"):
                validate_capture(root, root)

    def test_balanced_heads_and_heldout_guard(self):
        scores = np.arange(64)
        chosen, control = choose(scores, scores)
        self.assertEqual(chosen, [(3, 31), (3, 30), (6, 31), (6, 30)])
        self.assertEqual(control, [(3, 29), (3, 28), (6, 29), (6, 28)])
        with self.assertRaisesRegex(ValueError, "test frame"):
            selection(None, {}, list(HARD))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepare(root / "requests")
            rows = requests(root)
            self.assertEqual(len(rows), 16)
            self.assertEqual(rows[0]["sources"], [187, 140, 167, 138])
            self.assertTrue(all(len(set(r["sources"])) == 4 for r in rows))

    def test_only_training_labels_set_the_subspace(self):
        rng = np.random.default_rng(51)
        d = {i: rng.normal(size=(256, 16)) for i in ("train", "heldout")}
        labels = {"train": [dict(palm=[33, 25], elbow=[56, 56], shoulder=[75, 67])]}
        b, s = basis(d, labels)
        d["heldout"][:] = np.nan
        np.testing.assert_array_equal(b, basis(d, labels)[0])
        np.testing.assert_allclose(b.T @ b, np.eye(3), atol=1e-6)
        self.assertTrue((np.diff(s) <= 0).all())

    def test_click_mask_and_spatial_prior(self):
        rng = np.random.default_rng(32)
        links = rng.normal(size=(4, 256, 256))
        p = XY[23]
        before = features(p, links)
        links[:, 23, 23] = 1e5
        np.testing.assert_array_equal(before, features(p, links))
        self.assertFalse(np.array_equal(before, features(XY[35], links)))
        self.assertTrue(np.isfinite(relative_edges(links)).all())
        with self.assertRaisesRegex(ValueError, "outside"):
            localize(None, [-1, 10])
        scores = np.zeros((256, 2))
        scores[80, 0] = 10
        scores[200, 1] = 0.2
        paired = paired_maps(scores, XY[83], ([0, -24], [144, 144]))
        self.assertEqual(np.argmax(paired[:, 0]), 80)
        self.assertEqual(np.argmax(paired[:, 1]), 48)

    def test_wrong_arm_within_radius_and_ties(self):
        a = dict(palm=[10, 50], elbow=[10, 30], shoulder=[10, 15], clear=True)
        b = dict(palm=[30, 50], elbow=[30, 30], shoulder=[20, 15], clear=True)
        subjects = {"frame": {"arms": [a, b]}}
        self.assertEqual(link_scores(subjects, ["frame"], lambda *_: 0)["hits"], [0, 0])
        pairs = [("frame", arm, None, None) for arm in (a, b)]
        r = strict_hits([[a["elbow"], [18, 15]], [b["elbow"], b["shoulder"]]], pairs)
        self.assertEqual((r["paired_within"], r["paired_strict"]), (2, 1))
        with self.assertRaisesRegex(ValueError, "mismatched arms"):
            compare(
                {"detail": [dict(id="a", palm=a["palm"])]},
                {"detail": [dict(id="a", palm=b["palm"])]},
            )


if __name__ == "__main__":
    unittest.main()
