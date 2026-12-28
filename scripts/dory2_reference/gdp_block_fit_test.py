import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from gdp_block_fit import (
    GROUP_WIDTH, WIDTH, Replay, check_composition, check_teacher, check_training,
    combine, contributions, index_inputs, verify_choice,
)
from gdp_v_pack import digest


def visits():
    ids = [0, 2, 4, 9, 14, 25, 30, 35, 14, 25, 30, 35, 41, 44, 46, 48, 50]
    return [dict(physical=i, logical=j) for j, i in enumerate(ids)]


def capture():
    return dict(version=1, width=WIDTH, dtype="float32", endianness="little",
                order="row-major", prompts=[
                    dict(input="first", rows=2, ids=[1, 4], visits=visits()),
                    dict(input="second", rows=2, ids=[1, 5], visits=visits())])


class BlockFitTest(unittest.TestCase):
    def test_held_out_inputs_must_be_disjoint_and_complete(self):
        data = capture()
        _, matrices = index_inputs(data, ["first"], ["second"])
        self.assertEqual([m["layer"] for m in matrices if len(m["visits"]) == 2],
                         [14, 25, 30, 35])
        with self.assertRaisesRegex(ValueError, "overlapping"):
            index_inputs(data, ["first"], ["first"])
        data["prompts"][1]["ids"] = [1, 4]
        with self.assertRaisesRegex(ValueError, "duplicate prompt"):
            index_inputs(data, ["first"], ["second"])
        data = capture()
        for p in data["prompts"]:
            del p["visits"][8]
        with self.assertRaisesRegex(ValueError, "two-pass"):
            index_inputs(data, ["first"], ["second"])

    def test_replay_rejects_wrong_source_missing_visit_and_corrupt_bytes(self):
        data = capture()
        names, matrices = index_inputs(data, ["first"], ["second"])
        gate = np.ones(WIDTH, np.float32).tobytes()
        records = [dict(input=k, rows=n, visits=visits()) for k, n in names.items()]
        records[0]["visits"][0]["gate"] = digest(gate)
        manifest = dict(version=1, model_sha256="teacher", inputs_sha256="capture",
                        overlay_sha256=None, prompts=records, projections=[
                            dict(physical=m["layer"], type="BF16", sha256="test") for m in matrices])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "gdp_block_replay.json"
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "provenance"):
                Replay(root, "unrelated", "teacher", names, matrices)
            with self.assertRaisesRegex(ValueError, "provenance"):
                Replay(root, "capture", "different", names, matrices)
            replay = Replay(root, "capture", "teacher", names, matrices)
            for prompt in data["prompts"]:
                for visit in prompt["visits"]:
                    ref = replay.visits[prompt["input"]][visit["logical"]]
                    ref["output"] = visit["delta_sha256"] = digest(gate)
            check_teacher(data, replay)
            replay.visits["second"][8]["output"] = digest(b"different")
            with self.assertRaisesRegex(ValueError, "full graph"):
                check_teacher(data, replay)
            payload = root / "first.blk0.visit0.gate.f32"
            payload.write_bytes(gate)
            self.assertTrue(np.all(replay.tensor("first", 0, "gate") == 1))
            payload.write_bytes(bytes(len(gate)))
            with self.assertRaisesRegex(ValueError, "wrong content"):
                replay.tensor("first", 0, "gate")
            records[1]["visits"].pop()
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "reordered"):
                Replay(root, "capture", "teacher", names, matrices)

    def test_projection_can_hide_a_wrong_recurrent_group(self):
        # Equal final projections alone cannot certify group independence.
        class ReplayStub:
            def __init__(self, y):
                self.y = y

            def tensor(self, name, j, key):
                return self.y if key == "y" else target

        target = np.ones((1, WIDTH), np.float32)
        zero = np.zeros_like(target)
        choices = [0] * 7 + [1]
        bank = [ReplayStub(zero), ReplayStub(target)]
        mixed = zero.copy()
        mixed[:, -GROUP_WIDTH:] = 1
        record = {}
        verify_choice(bank, ReplayStub(mixed), "probe", 38, choices, target, target, record)
        self.assertEqual(record, {"actual": 0.0, "replay_error": 0.0})
        mixed[0, -GROUP_WIDTH] = 0
        with self.assertRaisesRegex(ValueError, "group 7 changed"):
            verify_choice(bank, ReplayStub(mixed), "probe", 38, choices, target, target, {})

    def test_small_reconstruction_error_can_reverse_a_close_win(self):
        scores = [dict(actual=0.001000001, candidates=[0.002, 0.001])]
        with self.assertRaisesRegex(ValueError, "uniform candidate"):
            check_training(scores, [1] * 7 + [0], 0)
        self.assertEqual(check_training(scores, [1] * 7 + [0], 0.000001), 0.001000001)

    def test_dense_projection_keeps_channel_mixing_and_nonuniform_gate(self):
        # A single output combines different policies, including the final channel
        # of group zero. Swapping projection axes or gating the inputs fails here.
        w = np.zeros((WIDTH, WIDTH), np.float32)
        w[7, [GROUP_WIDTH - 1, GROUP_WIDTH, -1]] = [2, -1, 4]
        w[12, [GROUP_WIDTH - 1, GROUP_WIDTH, -1]] = [1, 2, 1]
        gate = np.ones(WIDTH, np.float32)
        gate[[7, 12]] = [-2, 0.5]
        y0 = np.ones((2, WIDTH), np.float32)
        a, b = y0 + 2, y0 + 4
        b[1] += 2
        delta = contributions(y0, [a, b], w, gate)
        expected = y0.copy()
        expected[:, :GROUP_WIDTH] = a[:, :GROUP_WIDTH]
        expected[:, GROUP_WIDTH:2*GROUP_WIDTH] = b[:, GROUP_WIDTH:2*GROUP_WIDTH]
        actual = combine((y0 @ w.T) * gate, delta, [1, 2, 0, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(actual, (expected @ w.T) * gate)
        self.assertEqual(check_composition(actual.copy(), actual), 0)
        with self.assertRaisesRegex(ValueError, "reconstruction"):
            check_composition(actual * 1.01, actual)
        with self.assertRaisesRegex(ValueError, "nonfinite reference"):
            check_composition(actual, np.zeros_like(actual))


if __name__ == "__main__":
    unittest.main()
