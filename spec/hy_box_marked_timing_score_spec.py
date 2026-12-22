"""CPU checks for timing pairing and common trajectory support."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hy_box_marked_timing_score as score


def cases(seed=9017):
    command = "left" if seed == 9017 else "right"
    opposite = "right" if command == "left" else "left"
    result = {}
    for op in score.OPS:
        donor = op == "donor"
        result[op] = dict(
            seed=seed,
            op=op,
            reference="blue" if donor else "red",
            source="blue" if donor else "red",
            history="blue" if donor else "red",
            noise="noise",
            command=opposite if donor else command,
        )
        if op in ("repeat3", "step12", "step13"):
            result[op].update(
                commands=[command] * 8,
                injections={"repeat3": [1, 2, 3], "step12": [1, 2], "step13": [1, 3]}[
                    op
                ],
            )
    return result


@pytest.mark.parametrize("seed", score.SEEDS)
def test_pairing(seed):
    c = cases(seed)
    inputs = dict.fromkeys(c, ("noise", "cos", "sin"))
    score.check_pairing(seed, c, inputs)
    for op, key, value in [
        ("step12", "injections", [1, 3]),
        ("step13", "commands", ["right"] * 8 if seed == 9017 else ["left"] * 8),
        ("replace", "history", "blue"),
        ("repeat3", "noise", "different"),
        ("recipient", "source", "other"),
        ("donor", "command", c["recipient"]["command"]),
        ("step12", "seed", -1),
    ]:
        bad = dict(c)
        if op == "recipient" and key == "source":
            bad[op] = dict(c[op], **{key: value})
            # The case reader checks source against the source record.
            bad["step12"] = dict(c["step12"], source="red")
        else:
            bad[op] = dict(c[op], **{key: value})
        with pytest.raises(ValueError):
            score.check_pairing(seed, bad, inputs)
    with pytest.raises(ValueError, match="decoder"):
        score.check_pairing(seed, c, dict(inputs, step12=("other",)))
    with pytest.raises(ValueError, match="Incomplete"):
        score.check_pairing(
            seed, {k: v for k, v in c.items() if k != "replace"}, inputs
        )


def test_common_motion_uses_identical_support():
    tracks = {
        op: [{"table_xy": [i * (j + 1), 0]} for i in range(20)]
        for j, op in enumerate(("donor", *score.EDITS))
    }
    tracks["step12"][10] = None
    tracks["step13"][12] = None
    result = score.common_motion(tracks)
    assert result["common_frames"] == 18
    assert result["initial_common_frames"] == 8
    assert 10 not in result["frame_indices"] and 12 not in result["frame_indices"]
    assert result["rmse_vs_donor_px"]["replace"] > 0
    tracks["replace"][9] = None
    pair = score.common_motion(tracks, ("step12", "step13"))
    assert 9 in pair["frame_indices"]
    assert 9 not in score.common_motion(tracks)["frame_indices"]
    assert set(pair["rmse_vs_donor_px"]) == {"step12", "step13"}
    tracks["step13"][:5] = [None] * 5
    assert all(
        v is None for v in score.common_motion(tracks)["rmse_vs_donor_px"].values()
    )
    tracks["step13"].pop()
    with pytest.raises(ValueError, match="length"):
        score.common_motion(tracks)


def test_terminal_band_can_hide_motion_and_missing_data():
    edges = [{"left": 0, "right": 0} for _ in range(20)]
    track = [{"table_xy": [i, 0]} for i in range(20)]
    stop = score.trials.stop_exit(track, edges)
    assert stop["settled_from_frame"] is not None
    assert stop["last_half_second_px_s"] == 24
    track[-11] = None
    assert score.trials.stop_exit(track, edges)["last_half_second_px_s"] is None


def test_latent_interaction_is_zero_only_for_additive_fixture():
    a = np.array([3, 1, -1], dtype=np.float32)
    b, c = a + [1, 0, 0], a + [0, 1, 0]
    z = dict(replace=a, step12=b, step13=c, repeat3=b + c - a)
    simple = score.latent_interaction(z)
    assert simple["relative_residual"] == 0
    assert simple["step2_cosine"] == simple["step3_cosine"] == 1
    z["repeat3"] = b + [0, 0, 1]
    mixed = score.latent_interaction(z)
    assert mixed["step3_cosine"] == 0
    assert mixed["relative_residual"] == pytest.approx(1)
    zero = score.latent_interaction(dict.fromkeys(z, a))
    assert all(v is None for v in zero.values())
