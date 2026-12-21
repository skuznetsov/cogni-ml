"""Control tests for the released-region HyNomas experiment."""

import numpy as np
import torch
from hy_box_release import region, drive, calibration, readout, NAMES
from hy_box_probe import SHAPE


def test_release_wins_over_pin_and_preserves_the_carry():
    z = np.random.default_rng(76).standard_normal((3, *SHAPE), dtype=np.float32)
    mask = region()
    assert mask.shape == (16, 16, 1) and mask.sum() == 36
    assert mask[5, 6] and mask[4, 9] and mask[10, 12] and not mask[8, 7]
    eps, drivers = drive([{"seed": 4}] * 3, z)
    assert drivers.shape == (3, 4, *SHAPE)
    np.testing.assert_array_equal(drivers[:, 0], z)
    np.testing.assert_array_equal(
        drivers[:, :, mask[..., 0]], np.repeat(z[:, None, mask[..., 0]], 4, axis=1)
    )
    assert np.any(drivers[:, 2] != drivers[:, 0])
    np.testing.assert_array_equal(eps[:, 1], eps[:, 0])
    assert np.all(drivers[:, 2, 7:10, 3:6] == z[:, 7:10, 4:7])


def test_known_control_and_null():
    z = np.random.default_rng(91).standard_normal((3, *SHAPE), dtype=np.float32)
    a = calibration(z)
    np.testing.assert_array_equal(a[:, 0], a[:, 3])
    np.testing.assert_array_equal(a[:, 1, 6:10, 11:14], z[:, 6:10, 9:12])
    np.testing.assert_array_equal(a[:, 2, 6:10, 8:11], z[:, 6:10, 9:12])
    t = torch.from_numpy(a).reshape(12, 256, -1)
    out = readout(t)
    assert out.shape == (3, 3, len(NAMES))
    np.testing.assert_allclose(out[:, 0, NAMES.index("right")], 1, atol=1e-5)
    np.testing.assert_allclose(out[:, 1, NAMES.index("left")], 1, atol=1e-5)
    assert not out[:, 2].any()
    assert not out[:, :, NAMES.index("joint")].any()
    assert not out[:, :, NAMES.index("bg")].any()
    v = readout(2 * t[::4].repeat_interleave(4, dim=0) - t)
    np.testing.assert_allclose(v[:, 1, NAMES.index("left")], -1, atol=1e-5)


def test_sweep_covers_one_left_and_two_right_and_control_moves_b():
    from hy_box_release import move_control
    from hy_box_release_score import both_b, sites

    z = np.random.default_rng(217).standard_normal((3, *SHAPE), dtype=np.float32)
    mask = region(True)[:, :, 0]
    assert mask.sum() == 53 and mask[5:11, 7:15].all()
    _, d = drive([{"seed": 42}] * 3, z, True)
    np.testing.assert_array_equal(d[:, :, mask], np.repeat(z[:, None, mask], 4, axis=1))
    shifted = move_control(z)
    np.testing.assert_array_equal(shifted[:, 0], shifted[:, 3])
    for i in range(3):
        for j, dx in [(1, 64), (2, -32)]:
            assert both_b(sites(z[i], shifted[i, j]), dx)


def test_sampler_carries_joint_and_b_only_and_audit_catches_a_repin(tmp_path):
    import pytest
    from hy_box_release import trial
    from hy_box_release_trace import validate

    z = np.random.default_rng(91).standard_normal((12, *SHAPE), dtype=np.float32)
    eps, d = drive([{"seed": 4}] * 12, z, True)

    def tensor(a):
        return torch.from_numpy(a).reshape(48, 256, 32)

    def predict(x, owners, s, s2, observe):
        # Use a tiny observer stub so this exercises the actual sampler on CPU.
        observe.states = [torch.zeros(12, 3, len(NAMES))] * 109
        return x + 2

    folder = tmp_path / "sweep"
    trial(folder, predict, None, tensor(d), tensor(eps), [0.35, 0.175, 0.0], sweep=True)
    validate(folder, d, eps, [0.35, 0.175, 0.0], region(True))
    x = np.load(folder / "input-2.npy")
    x[0, 0, 5, 6, 0] = z[0, 5, 6, 0]
    np.save(folder / "input-2.npy", x)
    with pytest.raises(AssertionError):
        validate(folder, d, eps, [0.35, 0.175, 0.0], region(True))


def test_block_clamp_uses_each_own_neutral_and_never_changes_b_core():
    from hy_box_release_ablation import neutralize

    x = torch.arange(12 * 256, dtype=torch.float32).reshape(12, 256, 1)
    for top in (1, 4):
        fn = neutralize(top, x.device)
        y = fn(x)
        assert torch.equal(x[::4], y[::4])
        assert torch.equal(
            x.reshape(12, 16, 16)[:, 6:10, 9:12], y.reshape(12, 16, 16)[:, 6:10, 9:12]
        )
        changed = (x != y).reshape(3, 4, 16, 16)
        assert changed.sum() == 3 * 3 * 8
        assert changed[:, 1:, top : top + 2, 6:10].all()
        assert torch.equal(
            y.reshape(3, 4, 16, 16)[:, :, top : top + 2, 6:10],
            x[::4]
            .reshape(3, 1, 16, 16)[:, :, top : top + 2, 6:10]
            .expand(-1, 4, -1, -1),
        )


def test_trace_refuses_missing_or_out_of_order_layers():
    import pytest
    from hy_box_release import Trace

    trace = Trace()
    x = torch.zeros(4, 256, 1)
    trace(0, x, x, x)
    with pytest.raises(ValueError, match="Missing block"):
        trace(2, x, x, x)
    with pytest.raises(ValueError, match="Incomplete"):
        trace.finish()


def test_export_retains_layer_phase_and_matched_groups():
    from hy_box_release_trace import rows

    t = np.zeros((1, 109, 12, 3, len(NAMES)), dtype=np.float32)
    t[0, 49, 1::3, 1, 1] = [2, 3, 5, 90]
    t[0, 50, 1::3, 1, 1] = [4, 9, 11, 12]
    panel = list(rows("sweep", t, [0.35, 0.175]))
    assert len(panel) == 109 * 9
    selected = [r for r in panel if r[3] == 25 and r[5:7] == ["rigid", -32]]
    assert [(r[4], r[8]) for r in selected] == [("attention", 4), ("ffn", 10)]
    assert panel[-1][3:7] == [54, "ffn", "chain", -80]
