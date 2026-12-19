"""Check projection-width validation and transport routing."""

import unittest
from unittest.mock import patch

import numpy as np

import qwen_image21_phase_channels_bench as bench


class ChannelsBenchSpec(unittest.TestCase):
    def bases(self, codec):
        full = np.eye(bench.widths(codec)["chfull"], dtype="f")
        return {
            name: full[:, :width].copy() for name, width in bench.widths(codec).items()
        }

    def test_reject_swapped_or_corrupt_basis(self):
        for codec in ("qwen", "ideogram"):
            bases = self.bases(codec)
            bench.check_bases(bases, codec)
            for replacement in (
                bases["ch64"],
                bases["ch32"][:, ::-1],
                bases["ch32"] * np.float32(2),
                np.full_like(bases["ch32"], np.nan),
            ):
                with self.assertRaises(ValueError):
                    bench.check_bases(dict(bases, ch32=replacement), codec)

    def test_metadata_matches_budget_and_supervision_not_starting_losses(self):
        initial = {
            name: dict(
                sha256=name + "_init",
                method="fold",
                seed=913,
                epochs=40,
                train=576,
                val=64,
                previous="parent",
            )
            for name in bench.widths("qwen")
        }
        metadata = {
            name: dict(
                method="fold_features",
                initial=initial[name]["sha256"],
                seed=913,
                epochs=40,
                teacher_sha256="teacher",
                feature_targets_sha256="labels",
                sha256=name,
                before=dict(loss=i),
            )
            for i, name in enumerate(initial)
        }
        bench.check_metadata(metadata, initial)
        for change in (
            dict(train=9),
            dict(val=1),
            dict(previous="other"),
            dict(epochs=41),
        ):
            with self.assertRaises(ValueError):
                bench.check_metadata(
                    metadata, dict(initial, ch64=dict(initial["ch64"], **change))
                )
        for change in (
            dict(seed=9),
            dict(epochs=1),
            dict(teacher_sha256="other"),
            dict(feature_targets_sha256="other"),
            dict(initial="wrong"),
            dict(method="fold_rgb"),
            dict(sha256="ch12"),
        ):
            with self.assertRaises(ValueError):
                bench.check_metadata(
                    dict(metadata, ch32=dict(metadata["ch32"], **change)), initial
                )

    def test_routes_only_selected_width_to_fold_transport(self):
        states = {name: object() for name in bench.widths("qwen")}
        with patch.object(bench, "correct", return_value="result") as correct:
            net = object()
            for name in states:
                self.assertEqual(
                    bench.move_width(
                        states, 1, 0, "predict", "old", "stats", name, net
                    ),
                    "result",
                )
                correct.assert_called_with(
                    states[name], 1, 0, "predict", "old", "stats", "fold_features", net
                )
            with self.assertRaises(KeyError):
                bench.move_width(states, 1, 0, None, None, None, "unknown", net)


if __name__ == "__main__":
    unittest.main()
