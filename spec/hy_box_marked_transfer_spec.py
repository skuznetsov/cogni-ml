"""CPU checks for the block-39 marked transfer experiment."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hy_box_marked_transfer as t


def test_marked_inputs_do_not_name_either_identity():
    prompts = json.loads(
        (Path(__file__).parent / "fixtures/hy_box_i2v/marked.json").read_text()
    )
    for text in prompts.values():
        assert all(
            word not in text.lower().split() for word in ("blue", "red", "plus", "ring")
        )
    assert "white symbol" in prompts["reference"]


def test_only_other_seeds_in_fit(monkeypatch, tmp_path):
    # The dominant training axis would change if the test sample leaked in.
    grams = {9017: [100, 0, 0], 35161: [0, 4, 1], 52489: [0, 1, 3]}
    monkeypatch.setattr(
        t, "train_gram", lambda a, b, s: (np.diag(grams[s]).astype(np.float32), {})
    )
    monkeypatch.setattr(t, "CHANNELS", 3)
    monkeypatch.setattr(t, "RANK", 1)
    t.prepare_bases(tmp_path, None, None)
    u, record = t.load_basis(tmp_path, 9017)
    assert np.allclose(u @ u.T, np.diag([0, 1, 0]))
    assert record["held_out_retained"] == 0
    record["training"]["9017"] = {}
    (tmp_path / "bases/9017.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="contaminated"):
        t.load_basis(tmp_path, 9017)


def test_projection_is_tokenwise_and_controls_are_norm_matched():
    r = np.array([[[9, 2, 3], [7, 3, 2]]], np.float32)
    delta = np.array([[[0, 0, 0], [2, 1, 0]]], np.float32)
    u = np.eye(3, 1, dtype=np.float32)
    p, rand = t.controls(delta, u)
    assert np.allclose(r + p, [[[9, 2, 3], [9, 3, 2]]])
    assert not np.allclose(p, rand) and t.energy(rand) == pytest.approx(t.energy(p))
    assert np.array_equal(t.subspace(p, u), p)
    with pytest.raises(ValueError):
        t.controls(delta * 0, u)
    with pytest.raises(ValueError):
        t.fit(np.zeros((3, 3)), 1)


def test_match_requires_same_noise_different_sources():
    red = dict(
        seed=9017,
        noise="N",
        history="R",
        source="R0",
        sigmas=[1, 0],
        cache_sigma=0.2,
        torch="2.8",
        first_action=1,
        changed_token=9,
        full_segment_attention=True,
    )
    blue = dict(red, history="B", source="B0")
    t.match(blue, red)
    for key, value in (
        ("seed", 35161),
        ("noise", "X"),
        ("history", "R"),
        ("source", "R0"),
    ):
        with pytest.raises(ValueError):
            t.match(dict(blue, **{key: value}), red)


def test_actual_hook_patches_only_one_boundary_and_checks_recipient(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(t, "SHAPE", (1, 2, 3))
    probe = t.Transfer(tmp_path, "red")
    probe.name, probe.step, probe.dest = "recipient", 1, tmp_path
    probe.stats, probe.states, probe.patched, probe.velocities = {}, {}, {}, {}
    probe.u = np.eye(3, 1, dtype=np.float32)
    red = torch.ones(t.SHAPE, dtype=torch.bfloat16)
    probe.anchor = red.float().numpy() + 5
    probe.donor = probe.anchor + np.array([1, 2, 3], dtype=np.float32)
    probe.delta = probe.donor - probe.anchor
    probe.selected, probe.random = t.controls(probe.delta, probe.u)

    def call(x, i=39):
        return probe.after(i, x, None, lambda y, v: y, None, lambda j, y, txt: (y, txt))

    assert call(red) is red
    for name, expect in [
        ("full39", [7, 8, 9]),
        ("delta", [2, 3, 4]),
        ("projected", [2, 1, 1]),
    ]:
        probe.name = name
        assert call(red)[0, 0].tolist() == expect
        assert call(red, 38) is red and call(red, 40) is red
        with pytest.raises(ValueError, match="before the splice"):
            call(red + 1)
    probe.step = 2
    assert call(red) is red and torch.all(red == 1)


def test_trace_digest_catches_bf16_bit_flip(tmp_path, monkeypatch):
    x = torch.tensor([[[3.0, 5.0, -2.0]]], dtype=torch.bfloat16)
    monkeypatch.setattr(t, "SHAPE", tuple(x.shape))
    expected = t.save_state(tmp_path, 1, 39, x)
    assert np.array_equal(t.read_state(tmp_path, expected), x.float().numpy())
    words = np.load(tmp_path / "s1-b39.npy")
    words[0, 0, 0] ^= 1
    np.save(tmp_path / "s1-b39.npy", words)
    with pytest.raises(ValueError, match="Wrong block"):
        t.read_state(tmp_path, expected)
