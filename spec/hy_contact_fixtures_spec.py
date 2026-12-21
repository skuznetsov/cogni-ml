import numpy as np

from hy_contact_fixtures import decoys, flank_width
from hy_pivot_inputs import path_gap


def test_decoy_pairs_and_controls():
    rows = list(decoys())
    assert len(rows) == 16
    for a, b in zip(rows[::2], rows[1::2]):
        assert a["pair"] == b["pair"]
        assert (a["answer"], b["answer"]) == (0, 1)
        for key in ("points", "feet", "grab", "caption"):
            assert a[key] == b[key]
        assert not np.array_equal(a["frames"], b["frames"])
        for row in (a, b):
            frames = row["frames"]
            assert frames.shape == (8, 256, 256, 3)
            assert frames.dtype == np.uint8
            assert all(np.array_equal(frames[0], frame) for frame in frames)
            wrong = 1 - row["answer"]
            gap = path_gap(frames[0], row["points"], row["feet"])
            width = flank_width(frames[0], row["points"], row["feet"])
            assert gap[wrong] < gap[row["answer"]]
            assert width[wrong] < width[row["answer"]]


def test_removing_paint_only_changes_color():
    from hy_contact_fixtures import transfer

    rows = list(transfer())
    assert len(rows) == 32
    for painted, plain in zip(rows[:16], rows[16:], strict=True):
        for k in ("points", "feet", "grab", "answer"):
            assert painted[k] == plain[k]
        a, b = painted["frames"][0], plain["frames"][0]
        delta = (a != b).any(-1)
        assert delta.any()
        # Both halves must have exactly the same occupied pixels.
        np.testing.assert_array_equal(a.max(2) > 80, b.max(2) > 80)
        assert np.all(a[delta] >= 185)
        assert np.all((b[delta] >= 102) & (b[delta] < 151))
