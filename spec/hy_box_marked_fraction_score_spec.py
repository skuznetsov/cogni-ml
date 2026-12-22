"""CPU tests for fractional intervention pairing and common support."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hy_box_marked_fraction_score as score


def cases(seed):
    command = "left" if seed == 9017 else "right"
    opposite = "right" if command == "left" else "left"
    result = {}
    for op in score.OPS:
        donor = op == "donor"
        case = dict(
            seed=seed,
            op=op,
            reference="blue" if donor else "red",
            source="blue" if donor else "red",
            history="blue" if donor else "red",
            noise="noise",
            command=opposite if donor else command,
        )
        if op in ("step12", "repeat3", *score.FRACTIONS):
            case.update(
                commands=[command] * 8,
                injections=[1, 2] if op == "step12" else [1, 2, 3],
            )
        if op in score.FRACTIONS:
            case["third_strength"] = score.FRACTIONS[op]
        result[op] = case
    return result


@pytest.mark.parametrize("seed", score.timing.SEEDS)
def test_pairing(seed):
    c = cases(seed)
    inputs = dict.fromkeys(c, ("noise", "cos", "sin"))
    score.check_pairing(seed, c, inputs)
    for op, key, value in [
        ("frac25", "third_strength", 0.5),
        ("frac50", "injections", [1, 3]),
        ("frac75", "history", "blue"),
        ("repeat3", "noise", "different"),
        ("donor", "command", c["recipient"]["command"]),
        ("donor", "command", "up"),
        ("step12", "seed", -1),
    ]:
        with pytest.raises(ValueError):
            score.check_pairing(
                seed, dict(c, **{op: dict(c[op], **{key: value})}), inputs
            )
    with pytest.raises(ValueError, match="decoder"):
        score.check_pairing(seed, c, dict(inputs, frac25=("other",)))
    with pytest.raises(ValueError, match="Incomplete"):
        score.check_pairing(
            seed, {k: v for k, v in c.items() if k != "replace"}, inputs
        )


def test_receipts(tmp_path):
    folder = tmp_path / "trials" / "seed9017"
    folder.mkdir(parents=True)
    seed = tmp_path / "seed9017"
    seed.mkdir()
    for op, steps in (("step12", 2), ("repeat3", 3)):
        (seed / op).mkdir()
        (folder / f"{op}.json").write_text(
            json.dumps(
                {
                    "basis": "basis",
                    "injections": {
                        str(i): {"injected_sha256": str(i)} for i in range(1, steps + 1)
                    },
                }
            )
        )
    for op, strength in score.FRACTIONS.items():
        record = {
            "basis": "basis",
            "injections": {
                str(step): {
                    "strength": value,
                    "donor": "donor",
                    "injected_sha256": op if step == 3 else str(step),
                    "full_sha256": "3",
                    "input_sha256": "input",
                }
                for step, value in ((1, 1), (2, 1), (3, strength))
            },
        }
        (folder / f"{op}.json").write_text(json.dumps(record))
    score.check_trial_receipts(tmp_path, 9017)
    path = folder / "frac50.json"
    record = json.loads(path.read_text())
    record["injections"]["3"]["injected_sha256"] = "frac25"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="distinct"):
        score.check_trial_receipts(tmp_path, 9017)
    record["injections"]["3"]["injected_sha256"] = "frac50"
    record["injections"]["3"]["strength"] = 0.75
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="strength"):
        score.check_trial_receipts(tmp_path, 9017)


def test_common_motion_path_velocity_and_missing():
    names = ("donor", *score.DOSE)
    tracks = {
        op: [{"table_xy": [i * (j + 1), 0]} for i in range(30)]
        for j, op in enumerate(names)
    }
    silhouettes = {op: [{"prints_xy": [1]} for _ in range(30)] for op in names}
    tracks["frac25"][10] = None
    silhouettes["frac75"][15]["prints_xy"] = [1, 2]
    result = score.common_motion(tracks, silhouettes)
    assert result["common_frames"] == 28
    assert 10 not in result["frame_indices"] and 15 not in result["frame_indices"]
    assert 3 not in result["velocity_start_indices"]
    assert 10 not in result["velocity_start_indices"]
    assert result["velocity_start_indices"] == [16, 17]
    assert result["velocity_rmse_vs_donor_px_s"]["step12"] == pytest.approx(24)
    assert result["rmse_vs_donor_px"]["step12"] > 0
    pair = score.common_motion(tracks, silhouettes, ("step12", "frac50"))
    assert pair["common_frames"] == 30
    tracks["frac25"][:5] = [None] * 5
    result = score.common_motion(tracks, silhouettes)
    assert all(v is None for v in result["rmse_vs_donor_px"].values())
    assert all(v is None for v in result["velocity_rmse_vs_donor_px_s"].values())
    tracks["frac25"].pop()
    with pytest.raises(ValueError, match="length"):
        score.common_motion(tracks, silhouettes)


def test_small_side_patch_flagged_without_calling_it_a_second_object():
    frame = np.full((288, 512, 3), 200, dtype=np.uint8)
    frame[80:210, 180:320] = (190, 52, 36)
    frame[120:170, 210:245] = 240
    frames = [frame.copy()]
    frame[121:138, 278:300] = (137, 112, 107)
    frames.append(frame.copy())
    frame[112:154, 286:320] = 220  # open to the table
    frames.append(frame.copy())
    flags = score.extra_patches(frames)
    assert flags["all_thresholds"] == [1]
    assert all(xs == [1] for xs in flags["frames_by_threshold"].values())


def test_final_latent_fraction_separates_progress_from_off_axis_change():
    samples = {"step12": np.array([3.0, 2]), "repeat3": np.array([5.0, 2])}
    for op, alpha in score.FRACTIONS.items():
        samples[op] = samples["step12"] + np.array([alpha * 2, 0])
    samples["frac50"][1] += 2
    stats = score.latent_response(samples)
    assert stats["frac25"]["projection"] == 0.25
    assert stats["frac25"]["interpolation_error"] == 0
    assert stats["frac50"]["projection"] == 0.5
    assert stats["frac50"]["interpolation_error"] == 1
    with pytest.raises(ValueError, match="control"):
        score.latent_response(dict(samples, repeat3=samples["step12"]))
