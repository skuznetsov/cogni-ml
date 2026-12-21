"""The same rendering primitives must place a whole plate and its own fastener."""

import numpy as np
import pytest
from hy_box_panel import render, JOINTS
from hy_box_probe import MOVES


@pytest.mark.parametrize("layout", range(4))
def test_plate_moves_as_one_piece(layout):
    still = render(layout, "contact")
    for side, x in (("a", 96), ("b", 256)):
        pin = 224 if side == "a" else 288
        for dx in MOVES:
            frame = render(layout, "contact", actuator=side, dx=dx)
            # A forced foreground plate must cover the other one on overlap.
            np.testing.assert_array_equal(
                frame[176:336, x + dx : x + dx + 160], still[176:336, x : x + 160]
            )
            np.testing.assert_array_equal(
                frame[171:181, pin + dx - 5 : pin + dx + 5],
                still[171:181, pin - 5 : pin + 5],
            )
            if dx == 0:
                np.testing.assert_array_equal(frame, still)
            if side == "a":
                np.testing.assert_array_equal(frame[:, 320:], still[:, 320:])


def test_never_compute_link_motion_in_fixture():
    with pytest.raises(ValueError):
        render(0, JOINTS[1], actuator="a", dx=-32)


def test_equal_commands_and_free_right_core():
    from hy_box_pose import initial_states, footprint, carry
    from hy_box_probe import SHAPE

    rng = np.random.default_rng(916)
    z = rng.normal(size=(12, *SHAPE)).astype(np.float32)
    poses = rng.normal(size=(4, 4, *SHAPE)).astype(np.float32)
    poses[:, 0] = z[::3]
    d = initial_states(z, poses, "a")
    np.testing.assert_array_equal(d[:, 0], z)
    np.testing.assert_array_equal(
        d[:, :, :, 10:], np.repeat(z[:, None, :, 10:], 4, axis=1)
    )
    delta = (d - z[:, None]).reshape(4, 3, 4, *SHAPE)
    np.testing.assert_allclose(delta[:, 0], delta[:, 2], rtol=1e-6, atol=1e-6)
    assert np.any(delta[:, 0, 1, 5:11, 8:10])
    for move in MOVES:
        for side in ("a", "b"):
            assert not (footprint(side, move) & ~carry()).any()
        assert footprint("a", move)[5, (224 + move) // 32, 0]
    common = initial_states(z, poses, "a", history_only=True)
    np.testing.assert_array_equal(common[::3], common[2::3])
    np.testing.assert_array_equal(common[::3], d[::3])
    with pytest.raises(AssertionError):
        initial_states(z, poses[::-1], "a")


def test_capture_reads_only_intact_far_cells():
    from hy_box_pose import Window
    import torch

    window = Window()
    v = torch.arange(48 * 256).float().reshape(48, 256, 1)
    for i in range(54):
        window(i, v, v + 1, v + 2)
    a = window.finish()
    assert a.shape == (10, 3, 12, 4, 4, 2, 1)
    assert a[0, 0, 0, 0, 0, 0, 0] == 106
    assert a[-1, 2, 11, 3, 3, 1, 0] == 47 * 256 + 9 * 16 + 11 + 2
    with pytest.raises(ValueError):
        Window().finish()


def test_branch_carries_the_whole_sweep_and_resets_only_context(tmp_path):
    import torch
    from hy_box_pose import branch, carry

    # A fake denoiser changes every token. Re-imposing A or B will now fail.
    inputs = []

    def predict(x, owners, s, next_s, observe):
        inputs.append(x.clone())
        h = x[..., :1]
        for k in range(54):
            observe(k, h, h, h)
        return x + 5.0

    z = np.ones((12, 4, 16, 16, 32), dtype=np.float32)
    eps = torch.zeros((48, 256, 32))
    branch(predict, tmp_path / "test", z, eps, None)
    assert len(inputs) == 2
    torch.testing.assert_close(inputs[0], torch.full_like(eps, 0.65))
    inside = torch.from_numpy(carry().reshape(256))
    assert inside.sum() == 105
    assert torch.equal(inputs[1][:, inside], inputs[0][:, inside] + 5.0)
    torch.testing.assert_close(
        inputs[1][:, ~inside], torch.full_like(eps[:, ~inside], 0.825)
    )
    result = np.load(tmp_path / "test/final.npy")
    np.testing.assert_array_equal(result.reshape(48, 256, 32), (inputs[1] + 5).numpy())


def test_pose_bank_includes_the_half_token_move_and_reports_ties():
    from hy_box_pose import pose_scores

    rng = np.random.default_rng(838)
    bank = rng.standard_normal((4, 4, 16, 16, 32), dtype=np.float32)
    panel = np.repeat(bank, 3, axis=0)
    for side in ("a", "b"):
        scores = pose_scores(panel, bank, side)
        np.testing.assert_array_equal(scores.argmax(-1), np.tile(np.arange(4), (12, 1)))
        # The same clean pose entered twice has no identifying margin.
        tied = bank.copy()
        tied[:, 1] = tied[:, 3]
        scores = pose_scores(panel, tied, side)
        np.testing.assert_array_equal(scores[:, 3, 1], scores[:, 3, 3])
    with pytest.raises(ValueError):
        pose_scores(panel * 0, bank, "a")


def test_noise_rotation_preserves_exact_matching_within_every_group():
    from hy_box_pose import matched_noise
    from hy_box_probe import SEEDS, SHAPE

    rows = [dict(seed=s) for s in SEEDS for _ in JOINTS]
    z = np.zeros((12, *SHAPE), np.float32)
    original = matched_noise(rows, z)
    rotated = matched_noise(rows, z, rotate=True)
    assert not np.array_equal(original, rotated)
    np.testing.assert_array_equal(rotated, np.roll(original, -3, axis=0))
    np.testing.assert_array_equal(rotated, np.repeat(rotated[::3], 3, axis=0))
    np.testing.assert_array_equal(rotated, np.repeat(rotated[:, :1], 4, axis=1))
