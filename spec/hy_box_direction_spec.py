import numpy as np

from hy_box_direction import analyze, cosine, deltas, projection


def test_zero_vectors_are_unscored():
    z = np.zeros(3)
    x = np.array([2.0, 0.0, 0.0])
    assert cosine(z, x) is None
    assert projection(x, z) is None
    assert projection(z, x) == 0
    assert cosine(x, -x) == -1


def test_deltas_and_contact_adjusted_contrasts():
    # Small synthetic cells preserve all indexing axes used by the analysis.
    drive = np.zeros((10, 3, 12, 4, 1, 1, 3), dtype=np.float32)
    cal = np.zeros_like(drive)
    for case in range(12):
        link = case % 3
        drive[:, :, case, :, 0, 0, 2] = 10  # matched baseline cancels
        for cmd in range(1, 4):
            cal[:, 1:, case, cmd, 0, 0, 0] = 1 if cmd == 1 else -1
            drive[:, 1:, case, cmd, 0, 0, 0] = -cmd
            drive[:, 2, case, cmd, 0, 0, 1] = link * cmd
    assert np.array_equal(deltas(drive, 0, 3, 1)[2], [0, 2, 0])
    cases, pairs, contrasts = analyze(drive, cal, 1)
    row = next(r for r in cases if r["phase"] == "post_attn" and r["link"] == "rigid")
    assert row["cos_cal_64"] == -1
    assert row["cos_cal_-32"] == 1
    assert any(r["kind"] == "links" and r["link_a"] == "contact" for r in pairs)
    row = next(
        r
        for r in contrasts
        if r["phase"] == "ffn_update"
        and r["contrast"] == "chain_minus_contact_long_short"
    )
    assert row["norm"] == 2
    assert row["cos_left32"] is None  # Calibration FFN update is zero.


def test_signed_contrast_averages_each_layout_before_comparing():
    from hy_box_direction import matched, advantage

    unit = np.array([1.0, 0.0])
    assert advantage(unit, -unit, unit) == 2
    assert advantage(unit * 0, -unit, unit) is None
    scores = np.zeros((4, 10, 3, 3))
    scores[:, :, 1, 1] = 0.3
    scores[:, :, 2, 2] = 0.8
    scores[:, :, 0, 2] = 0.7
    scores[0, 0, 1, 1] = -1.7
    a, b = matched(scores)
    np.testing.assert_allclose(a, [0.1, 0.3, 0.3, 0.3])
    np.testing.assert_allclose(b, [0.1] * 4)


def test_window_summary_preserves_groups_and_rejects_partial_windows():
    import pytest
    from hy_box_direction import layout_means

    # Layout 0 has a single outlying layer. Layout 3 has missing evidence.
    rows = [
        dict(layout=i, layer=j, signal=1.0) for i in range(4) for j in range(22, 32)
    ]
    rows[0]["signal"] = 11
    rows[-1]["signal"] = None
    result = layout_means(rows, "signal")
    np.testing.assert_array_equal(result, [2, 1, 1, np.nan])
    with pytest.raises(ValueError):
        layout_means(rows[:-1] + [rows[0]], "signal")
