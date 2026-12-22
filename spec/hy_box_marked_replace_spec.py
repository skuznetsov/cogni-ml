"""Check the coefficient swap independently of the denoiser and decoder."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hy_box_marked_replace as swap


def test_replace_preserves_orthogonal_complement_per_token():
    rng = np.random.default_rng(52489)
    r, b = rng.normal(size=(2, 1, 27, 12)).astype(np.float32)
    q = np.linalg.qr(rng.normal(size=(12, 12)))[0].astype(np.float32)
    u, v = q[:, :4], q[:, 4:]
    y = swap.replace(r, b, u)
    np.testing.assert_allclose(y @ u, b @ u, atol=2e-6)
    np.testing.assert_allclose(y @ v, r @ v, atol=2e-6)
    np.testing.assert_allclose(swap.replace(y, r, u), r, atol=2e-6)
    assert np.array_equal(swap.replace(r, r, u), r)
    with pytest.raises(ValueError):
        swap.replace(r, b[:, :1, :1], u)


def test_replacement_drops_original_coefficient_even_when_donor_is_stationary():
    u = np.eye(3, dtype=np.float32)[:, :1]
    r = np.array([[9, 3, 5], [-4, 2, 0]], dtype=np.float32)
    b = np.array([[0, 20, 40], [0, 10, 15]], dtype=np.float32)
    assert np.array_equal(swap.replace(r, b, u), [[0, 3, 5], [0, 2, 0]])


def test_first_step_replay_checks_rounded_latents():
    x = torch.ones(3, dtype=torch.bfloat16)
    v = torch.tensor([-3.0, 1.0, 0.3])
    expected = swap.model.tensor_hash((x.float() - 0.125 * v).bfloat16())
    assert swap.check_step(x, v, -0.125, expected) == expected
    with pytest.raises(ValueError, match="replay"):
        swap.check_step(x, -v, -0.125, expected)


def test_actual_hook_replays_both_suffixes_before_swapping_only_step_one(tmp_path):
    probe = swap.Replacement(tmp_path)
    img = torch.ones((1, 2, 4), dtype=torch.bfloat16)
    base = img * 4
    add = img * 2
    new = img * 3
    probe.dt = -0.25
    probe.expected = swap.model.digest(img.view(torch.int16).numpy().tobytes())
    probe.replay = {"replace": add}
    probe.patches = {"replace": new}
    probe.info = {"replace": dict(control="projected")}
    probe.arms = {
        name: dict(steps=[dict(sha256=swap.model.tensor_hash(base + probe.dt * value))])
        for name, value in (("recipient", img), ("projected", add))
    }
    probe.oracle = new.float().numpy()
    probe.begin("replace", 1, base, 1.0)
    txt = object()
    seen = []

    def advance(index, state, caption):
        assert caption is txt
        seen.append(index)
        return state, caption

    def run(i, state):
        return probe.after(i, state, None, lambda x, _: x, txt, advance)

    assert run(38, img) is img and run(40, img) is img and not seen
    assert torch.equal(run(39, img), new)
    assert seen == list(range(40, 54)) * 2
    assert probe.info["replace"]["control_velocity"]["projection"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="Unmatched"):
        run(39, img + 1)
    probe.arms["projected"]["steps"][0]["sha256"] = "bad"
    with pytest.raises(ValueError, match="replay"):
        run(39, img)
    probe.begin("replace", 2, base, 0.9)
    assert run(39, img) is img


def test_appearance_basis_rejects_wrong_fold_and_corruption(tmp_path, monkeypatch):
    monkeypatch.setattr(swap, "CHANNELS", 8)
    monkeypatch.setattr(swap, "RANK", 2)
    folder = tmp_path / "contrastive" / "seed52489"
    folder.mkdir(parents=True)
    u = np.eye(8, 2, dtype=np.float32)
    np.save(folder / "basis.npy", u)
    meta = dict(
        held_out=52489,
        block=39,
        rank=2,
        training={"9017": {}, "35161": {}},
        sha256=swap.model.digest(u.tobytes()),
    )
    import json

    for entry, accepted in [
        (meta, True),
        (dict(meta, block=38), False),
        (dict(meta, held_out=9017), False),
        (dict(meta, training={"9017": {}, "52489": {}}), False),
        (dict(meta, sha256="wrong"), False),
    ]:
        (folder / "probe.json").write_text(json.dumps(entry))
        if accepted:
            assert np.array_equal(swap.contrast_basis(tmp_path, 52489)[0], u)
        else:
            with pytest.raises(ValueError, match="basis"):
                swap.contrast_basis(tmp_path, 52489)
