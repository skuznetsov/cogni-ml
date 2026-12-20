"""Negative controls for the withheld-detail experiment."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import qwen_image21_restoration as r  # noqa: E402


def test_blind_pixels_and_provenance():
    rng = np.random.default_rng(7)
    original = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
    for name, case in r.CASES.items():
        m = r.region(name)
        assert 5000 < m.sum() < 512 * 512 // 2
        x = original.copy()
        x[m] ^= 255
        a, b = r.erase(original, m), r.erase(x, m)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a[~m], original[~m])
        r.validate_sources(case)
        with pytest.raises(ValueError):
            r.validate_sources([case[0], case[0], case[2]])
        for engine in ("qwen", "ideogram"):
            prompt = r.instruction(name, engine).lower()
            assert all(
                s not in prompt
                for s in ["drug", "facts", "0.6", "glycol", "four", "five"]
            )


def test_transfer_uses_only_visible_anchors_and_references(tmp_path):
    for name in r.CASES:
        m = r.region(name)
        folder = tmp_path / name
        folder.mkdir()
        target = np.full((512, 512, 3), 220, np.uint8)
        for x, y in r.ANCHORS[name][0]:
            assert not m[y, x]
        for donor in ("ref1", "ref2"):
            r.write(folder / (donor + ".png"), np.full_like(target, 48))
        r.write(folder / "mask.png", m.astype(np.uint8) * 255)
        r.write(folder / "masked.png", r.erase(target, m))
        r.transfer(tmp_path, name)  # No original or landmark truth is on disk.
        missing = r.read(folder / "missing.png")[:, :, 0] > 0
        partial = r.read(folder / "partial.png")
        full = r.read(folder / "transfer.png")
        assert not missing[~m].any()
        assert 0 < missing.sum() < m.sum()
        assert (full[m] == 48).all()
        np.testing.assert_array_equal(partial, r.erase(full, missing))
        np.testing.assert_array_equal(full[~m], target[~m])


def test_disagreement_is_not_evidence():
    for name in r.CASES:
        m = r.region(name)
        blank = np.zeros((512, 512, 3), np.uint8)
        _, trusted = r.register(name, r.erase(blank, m), m, [blank, blank + 200])
        assert not trusted.any()
        with pytest.raises(ValueError, match="erased"):
            r.register(name, blank, m, [blank, blank])
