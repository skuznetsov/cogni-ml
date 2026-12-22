"""CPU checks for the block-39 trial scorer."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hy_box_marked_trials_score as score
from hy_box_marked_measure_spec import scene


def cases():
    result = {}
    for op in score.OPS:
        blue = op == "donor"
        result[op] = dict(
            seed=35161,
            op=op,
            reference="blue" if blue else "red",
            history="blue" if blue else "red",
            source="blue" if blue else "red",
            noise="same",
            command="left" if blue else "right",
        )
        if op in score.NEW:
            commands, injections = score.schedules("right")[op]
            result[op].update(
                commands=commands, injections=injections, command=commands[0]
            )
    return result


def test_schedules_and_provenance():
    c = cases()
    inputs = dict.fromkeys(c, ("noise", "cos", "sin"))
    score.check_pairing(35161, c, inputs)
    for op, key, value in [
        ("aligned", "injections", [1, 2]),
        ("caption_only", "commands", ["right"] * 8),
        ("red_target", "history", "blue"),
        ("repeat3", "noise", "changed"),
        ("same_red", "source", "blue"),
        ("donor", "command", "right"),
    ]:
        bad = dict(c, **{op: dict(c[op], **{key: value})})
        with pytest.raises(ValueError):
            score.check_pairing(35161, bad, inputs)
    with pytest.raises(ValueError, match="decoder"):
        score.check_pairing(35161, c, dict(inputs, aligned=("other",)))
    with pytest.raises(ValueError, match="Incomplete"):
        score.check_pairing(
            35161, {k: v for k, v in c.items() if k != "replace"}, inputs
        )


def test_edge_clipping_and_return():
    image = scene()
    clipped = np.roll(image, -220, axis=1)
    edges = score.edge_observations([image, clipped])
    assert edges[0]["left"] == 0
    assert edges[1]["left"] > 15
    track = [{"table_xy": [0, 0]}] * 8 + [None] * 8
    e = [{"left": 0, "right": 0} for _ in track]
    e[8]["left"] = 30
    assert score.stop_exit(track, e)["possible_exits"] == [{"side": "left", "frame": 8}]
    track[15] = {"table_xy": [10, 0]}
    assert score.stop_exit(track, e)["possible_exits"] == []
    assert score.stop_exit(track, e)["end_x_px"] is None
    with pytest.raises(ValueError):
        score.stop_exit(track, e[:-1])


def test_endpoint_requires_support_and_retains_stop():
    track = [{"table_xy": [i, 0]} for i in range(16)]
    track += [{"table_xy": [16, 0]}] * 8
    edges = [{"left": 0, "right": 0}] * len(track)
    stop = score.stop_exit(track, edges)
    assert stop["end_x_px"] == pytest.approx(12.5)
    assert stop["final_step_px"] == pytest.approx(4.5)
    assert stop["possible_exits"] == []


def test_endpoint_is_not_necessarily_a_stop():
    edges = [{"left": 0, "right": 0}] * 24
    track = [{"table_xy": [i * 2, 0]} for i in range(24)]
    assert score.stop_exit(track, edges)["settled_from_frame"] is None
    track[-8:] = [{"table_xy": [40, 0]}] * 8
    assert score.stop_exit(track, edges)["settled_from_frame"] == 16
    track[-2] = None
    assert score.stop_exit(track, edges)["settled_from_frame"] is None


def test_neutral_symbol_ignores_faded_rim_but_rejects_ambiguous_centers():
    frame = np.full((288, 512, 3), [160, 140, 124], dtype=np.uint8)
    frame[110:150, 220:260] = 190
    matrix = [[1, 0, 10], [0, 1, -5]]
    assert score.neutral_symbol(frame, None, 40) is None
    rows = [{"table_matrix": matrix}] * 8
    ops = ("donor", "repeat3")
    data = score.fade_diagnostic(
        {op: [frame] * 8 for op in ops},
        {
            op: dict(
                silhouette=dict(frames=rows),
                edge_observations=[dict(left=0, right=0)] * 8,
            )
            for op in ops
        },
    )
    for threshold in (35, 40, 45):
        diagnostic = data[threshold]
        assert diagnostic["motion"]["rmse_px"] == 0
        symbol = diagnostic["operations"]["repeat3"]["symbols"][0]
        assert symbol["table_xy"] == [229.5, 134.5]
        assert symbol["rim_rgb"] == [160, 140, 124]
    frame[110:150, 340:380] = 200
    assert score.neutral_symbol(frame, matrix, 40) is None
