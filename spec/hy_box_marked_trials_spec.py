"""Exercise the real trial hook on tiny CPU states and challenge replay guards."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hy_box_marked_trials as trials


def test_caption_schedule_and_truncation_guards():
    schedule = trials.model.caption_schedule
    assert schedule("left", 8) == ("left",) * 8
    for bad in (("left",) * 7, ("right",) * 9, ("left",) * 7 + ("up",)):
        with pytest.raises(ValueError):
            schedule(bad, 8)
    for seed in trials.model.SEEDS:
        original, desired = trials.transfer.directions(seed)
        plan = trials.schedules(seed)
        assert plan["aligned"] == plan["caption_only"] == (original,) + (desired,) * 7
        assert plan["repeat3"] == plan["same_red"] == (original,) * 8
        assert plan["red_target"] == (desired,) * 8
    with pytest.raises(ValueError, match="partial probe"):
        trials.model.run(None, [], prefix_steps=3)


def fixture(monkeypatch, tmp_path, cls=trials.Trials):
    probe = cls(tmp_path, tmp_path, tmp_path)
    probe.dest = tmp_path
    img = torch.tensor([[[1, 2], [3, 4]]], dtype=torch.bfloat16)
    monkeypatch.setattr(trials, "SHAPE", tuple(img.shape))
    probe.red = {
        key: trials.model.digest(img.view(torch.int16).numpy().tobytes())
        for key in ("recipient", "oracle")
    }
    probe.blue = {i: img.float().numpy() + i for i in (1, 2, 3)}
    probe.oracle = img.float().numpy() - 5
    probe.basis = np.array([[1], [0]], dtype=np.float32)
    first = img.clone()
    first[..., 0] += 1
    probe.control = dict(
        injected_sha256=trials.model.tensor_hash(first),
        first_step="swapped",
        recipient_step="base",
        basis="test",
    )
    return probe, img


@pytest.mark.parametrize(
    "op,offsets",
    [
        ("same_red", [-5]),
        ("aligned", [1]),
        ("repeat3", [1, 2, 3]),
        ("red_target", []),
        ("caption_only", []),
    ],
)
def test_schedule_uses_live_recipient_and_fresh_donor(
    op, offsets, monkeypatch, tmp_path
):
    probe, original = fixture(monkeypatch, tmp_path)
    for step in range(1, 9):
        # State outside the basis varies on each step and must survive the swap.
        live = original.clone()
        live[..., 1] += step - 1
        probe.begin(op, step, None, 0)
        assert probe.after(38, live, None, None, None, None) is live
        result = probe.after(39, live, None, None, None, None)
        expected = live.clone()
        if step <= len(offsets):
            expected[..., 0] += offsets[step - 1]
        assert torch.equal(result, expected)
        probe.end(None, "swapped" if offsets else "base")
    info = trials.read(tmp_path / f"{op}.json")
    assert list(map(int, info["injections"])) == list(range(1, len(offsets) + 1))


def test_bad_first_latent_and_prefix_are_rejected(monkeypatch, tmp_path):
    probe, img = fixture(monkeypatch, tmp_path)
    probe.begin("aligned", 1, None, 1.0)
    with pytest.raises(ValueError, match="input"):
        probe.after(39, img + 1, None, None, None, None)
    probe.begin("aligned", 1, None, 1.0)
    probe.after(39, img, None, None, None, None)
    with pytest.raises(ValueError, match="Euler"):
        probe.end(None, "base")
    donor = trials.Donor(tmp_path)
    donor.step, donor.states = 2, {2: "state"}
    donor.steps = [{"sha256": "s1"}, {"sha256": "s2"}]
    with pytest.raises(ValueError, match="Blue replay"):
        donor.end(None, "s1")


@pytest.mark.parametrize("op,steps", [("step12", (1, 2)), ("step13", (1, 3))])
def test_timing_reuses_euler_prefix_and_matching_donor(
    monkeypatch, tmp_path, op, steps
):
    probe, original = fixture(monkeypatch, tmp_path, trials.Timing)
    probe.second = {"step12": "three", "step13": "single"}
    edited = original.float()
    edited[..., 0] += 2
    probe.second_swap = trials.model.tensor_hash(edited.bfloat16())
    for step in range(1, 9):
        probe.begin(op, step, None, 0)
        result = probe.after(39, original, None, None, None, None)
        expected = original.clone()
        if step in steps:
            expected[..., 0] += step
        assert torch.equal(result, expected)
        if step <= 2:
            with pytest.raises(ValueError, match="prefix"):
                probe.end(None, "wrong")
        probe.end(None, "swapped" if step == 1 else probe.second[op])
    record = trials.read(tmp_path / f"{op}.json")
    assert tuple(map(int, record["injections"])) == steps


def test_second_swap_must_match_even_if_the_euler_digest_matches(monkeypatch, tmp_path):
    probe, original = fixture(monkeypatch, tmp_path, trials.Timing)
    probe.second = {"step12": "three"}
    probe.second_swap = "wrong"
    for step in (1, 2):
        probe.begin("step12", step, None, 0)
        probe.after(39, original, None, None, None, None)
    with pytest.raises(ValueError, match="Second injection"):
        probe.end(None, "three")


@pytest.mark.parametrize(
    "op,alpha",
    [
        ("frac25", 0.25),
        ("frac50", 0.5),
        ("frac75", 0.75),
        ("frac8125", 13 / 16),
        ("frac8750", 14 / 16),
        ("frac9375", 15 / 16),
    ],
)
def test_third_step_strength_and_replay(monkeypatch, tmp_path, op, alpha):
    cls = trials.UpperFraction if alpha > 0.75 else trials.Fraction
    probe, original = fixture(monkeypatch, tmp_path, cls)
    probe.second = {op: "three"}
    for step in range(1, 9):
        live = original.clone()
        live[..., 1] += step - 1
        expected = live.clone()
        if step <= 3:
            expected[..., 0] += step
        if step == 2:
            probe.second_swap = trials.model.tensor_hash(expected)
        if step == 3:
            probe.third_swap = trials.model.tensor_hash(expected)
            expected[..., 0] = live[..., 0] + step * alpha
        probe.begin(op, step, None, 0)
        result = probe.after(39, live, None, None, None, None)
        assert torch.equal(result, expected)
        probe.end(None, "swapped" if step == 1 else "three")
    edits = trials.read(tmp_path / f"{op}.json")["injections"]
    assert [e["strength"] for e in edits.values()] == [1, 1, alpha]
    assert edits["3"]["full_sha256"] == probe.third_swap
    assert edits["3"]["relative_coordinate_error"] == 0
    probe.begin(op, 3, None, 0)
    with pytest.raises(ValueError, match="Third injection"):
        probe.after(39, original, None, None, None, None)


def test_fraction_scales_projection_before_bfloat_rounding(monkeypatch, tmp_path):
    probe, live = fixture(monkeypatch, tmp_path, trials.Fraction)
    probe.basis = np.array([[0.8], [0.6]], dtype=np.float32)
    probe.blue[3] = live.float().numpy() + 1
    probe.edits = {}
    # Projecting (1, 1) onto (0.8, 0.6) gives (1.12, 0.84).
    delta = torch.tensor([1.12, 0.84])
    full = (live.float() + delta).bfloat16()
    probe.third_swap = trials.model.tensor_hash(full)
    probe.begin("frac25", 3, None, 0)
    actual = probe.after(39, live, None, None, None, None)
    expected = (live.float() + delta / 4).bfloat16()
    twice_rounded = (live.float() + (full.float() - live.float()) / 4).bfloat16()
    assert torch.equal(actual, expected)
    assert not torch.equal(actual, twice_rounded)
