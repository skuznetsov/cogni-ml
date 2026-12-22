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


def fixture(monkeypatch, tmp_path):
    probe = trials.Trials(tmp_path, tmp_path, tmp_path)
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
