"""Controls for first-segment counterfactuals and signed trajectory readouts."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from hy_box_film import (
    check_controls,
    digest,
    interventions,
    observe,
    read_text,
    schedule,
    splice,
    text_sdpa,
)
from hy_box_film_score import (
    cut_effects,
    similarity,
    spatial_alignment,
    temporal_alignment,
    temporal_share,
)


def test_temporal_differences_ignore_static_contrast_and_keep_the_sign():
    series = np.array([[1.0, 0.0], [2.0, 5.0], [5.0, 2.0]])
    static = np.broadcast_to([800.0, 300.0], series.shape)
    assert temporal_alignment(static + series, series) == pytest.approx(1)
    assert temporal_alignment(static - series, series) == pytest.approx(-1)
    assert temporal_alignment(series, static) is None
    assert temporal_alignment(static, series) is None


def test_spatial_patterns_ignore_per_slot_brightness():
    pattern = np.array([[[1.0, 3.0]], [[8.0, 2.0]]])
    offset = np.array([4.0, 11.0])[:, None, None]
    assert spatial_alignment(offset + pattern, pattern) == pytest.approx(1)
    assert spatial_alignment(offset - pattern, pattern) == pytest.approx(-1)
    assert spatial_alignment(np.ones_like(pattern), pattern) is None


def test_conditioning_chain_rejects_prefix_leakage_and_changed_prompt(tmp_path):
    prompts = Path(__file__).parent / "fixtures/hy_box_film/prompts.json"
    (tmp_path / "prompts.json").write_bytes(prompts.read_bytes())
    for i, (arm, prompt) in enumerate(json.loads(prompts.read_text()).items()):
        a = np.zeros((3, 3584), dtype=np.float32)
        a[2] = i
        path = tmp_path / f"{arm}.text.npy"
        np.save(path, a)
        meta = dict(
            array_sha256=digest(path.read_bytes()),
            prompt_sha256=digest(prompt.encode()),
            state=26,
            crop_start=108,
            final_norm=False,
            attention_mask=[1] * 111 + [0] * 1277,
            token_ids=[0] * 110 + [i] + [0] * 1277,
        )
        path.with_suffix(".json").write_text(json.dumps(meta))
    assert read_text(tmp_path)[1] == 2
    a[0] = 1
    np.save(path, a)
    with pytest.raises(ValueError, match="provenance"):
        read_text(tmp_path)
    meta["array_sha256"] = digest(path.read_bytes())
    path.with_suffix(".json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="prefix"):
        read_text(tmp_path)
    (tmp_path / "prompts.json").write_text(
        prompts.read_text().replace("blue box", "green box")
    )
    with pytest.raises(ValueError, match="provenance"):
        read_text(tmp_path)


def test_shared_noise_nonuniform_schedule_and_splice_direction():
    np.testing.assert_array_equal(
        schedule(), np.array([1, 0.9375, 5 / 6, 0.625, 0], np.float32)
    )
    image = torch.tensor([[3.0], [7.0]])
    text = torch.tensor([[31.0], [73.0]])
    visual, prompt = splice(image, text)
    assert visual[:, 0].tolist() == [3, 7, 7]
    assert prompt[:, 0].tolist() == [31, 73, 31]
    visual, prompt = splice(visual, prompt, donor=0)
    assert visual[:, 0].tolist() == [3, 7, 7, 3]
    assert prompt[:, 0].tolist() == [31, 73, 31, 73]


def test_null_and_terminal_are_not_interchangeable():
    arms = ["left", "right", "null", "cut53"]
    x = torch.tensor([3, 7, 3, 7])
    check_controls(arms, x, 1)
    x[3] = 6
    check_controls(arms, x, 2)
    with pytest.raises(ValueError, match="Terminal"):
        check_controls(arms, x, 1)
    x[2] = 4
    with pytest.raises(ValueError, match="null"):
        check_controls(arms, x, 2)


def test_cut_orientation_and_static_confound(monkeypatch):
    base = np.zeros((2, 1))
    target = np.array([[2.0], [4.0]])
    arms = {
        k: target if donor else base
        for rows in interventions(True).values()
        for k, donor in rows
    }
    arms["null"] = base
    arms["cut11"] = np.full_like(base, 3.0)
    monkeypatch.setattr(
        "hy_box_film_score.read_step", lambda root, step, record, keys: [arms[keys[0]]]
    )
    rows = {v["arm"]: v for v in cut_effects(None, 1, dict(sweep=True), base, target)}
    assert rows["reverse"]["full"]["projection"] == 1
    assert rows["cut11"]["full"]["projection"] == 0.9
    assert rows["cut11"]["dynamic"]["projection"] == 0
    assert rows["null"]["full"]["projection"] == 0
    arms["cut53"] = base
    with pytest.raises(ValueError, match="endpoint"):
        cut_effects(None, 1, dict(sweep=True), base, target)


def test_unpadded_attention_matches_masked_prefix():
    torch.manual_seed(4)
    q, k, v = torch.randn(3, 2, 5, 3, 4)
    v[:, 3:] = 1e6
    mask = torch.tensor([[True] * 3 + [False] * 2] * 2)
    full = text_sdpa(q, k, v, attn_mask=mask)
    compact = text_sdpa(q[:, :3], k[:, :3], v[:, :3], attn_mask=mask[:, :3])
    torch.testing.assert_close(full[:, :3], compact)


def test_attention_adds_signal_ffn_can_cancel_it():
    z = torch.zeros(3, 4, 2)
    h = z.clone()
    h[1] = 3
    h[2] = -17
    maps, lens = observe(z, h, z, lambda x, v: x, torch.ones(3))
    assert maps[:, 0, 0].tolist() == [9, 0]
    assert maps[:, 1, 0].tolist() == [9, 9]
    assert lens[:, 0, 0].tolist() == [3, 0]


def test_signed_score_separates_magnitude_from_direction_and_time():
    r = np.array([[1.0, 0.0], [-1.0, 0.0]])
    assert temporal_share(r) == 1
    assert temporal_share(np.ones_like(r)) == 0
    assert temporal_share(r * 0) is None
    assert similarity(-r, r)["projection"] == -1
    assert similarity(2 * r, r)["cosine"] == 1
    assert similarity(2 * r, r)["relative_error"] == 1
    assert similarity(0 * r, r)["cosine"] is None
    with pytest.raises(ValueError):
        similarity(r, 0 * r)


def test_sweep_keeps_reference_and_block31_trajectories(tmp_path, monkeypatch):
    import hy_box_film as film

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.img_norm2 = torch.nn.Identity()

        def forward(self, i, t, *args, **kwargs):
            return self.img_norm2(i + t[:, :1] / 64), t

    class Patch:
        def forward_flat(self, x):
            return x

    rows = np.zeros((2, 1, 32), dtype=np.float32)
    rows[1] = 1
    monkeypatch.setattr(film, "read_text", lambda root: (rows, 0))
    monkeypatch.setattr(
        film,
        "prelude",
        lambda: (
            None,
            None,
            lambda q, t, m: q,
            lambda t: t,
            Patch(),
            lambda i, v: i / 2,
        ),
    )
    monkeypatch.setattr(film.scene, "make_block", lambda *args: Block())
    monkeypatch.setattr(film, "GRID", (2, 1, 1))
    monkeypatch.setattr(film, "SHAPE", (2, 1, 1, 32))
    monkeypatch.setattr(film, "DEVICE", "cpu")
    monkeypatch.setattr(torch.mps, "synchronize", lambda: None)
    monkeypatch.setattr(torch.mps, "driver_allocated_memory", lambda: 0, raising=False)
    base, sweep = tmp_path / "base", tmp_path / "sweep"
    for p in (base, sweep):
        p.mkdir()
        film.run(p, 42, sweep=p == sweep)
    for a in base.glob("*.npy"):
        assert a.read_bytes() == (sweep / a.name).read_bytes()
    for step in range(1, 5):
        assert (sweep / f"null.step{step}.npy").read_bytes() == (
            sweep / f"left.step{step}.npy"
        ).read_bytes()
    assert (sweep / "cut53.step1.npy").read_bytes() == (
        sweep / "right.step1.npy"
    ).read_bytes()
    assert (sweep / "cut53.step4.npy").read_bytes() != (
        sweep / "right.step4.npy"
    ).read_bytes()
