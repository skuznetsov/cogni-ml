"""Tests for the observed-motion control loader."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location(
    "hy_pivot_real", Path(__file__).resolve().parents[1] / "scripts/hy_pivot_real.py"
)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def test_case_contract(tmp_path, monkeypatch):
    for source in ("6321", "6322"):
        path = tmp_path / "real-videos" / f"IMG_{source}.MOV"
        path.parent.mkdir(exist_ok=True)
        path.touch()
        monkeypatch.delenv(f"HY_REAL_{source}", raising=False)

    calls = []

    def fake_decode(path, start, indices):
        calls.append((path, start, indices))
        return np.zeros((8, 256, 256, 3), dtype=np.uint8)

    monkeypatch.setattr(module, "decode_frames", fake_decode)
    cases = module.real_cases(tmp_path)
    assert len(cases) == len(calls) == 2
    assert {c["answer"] for c in cases} == {0, 1}
    for case in cases:
        assert case["frames"].shape == (8, 256, 256, 3)
        assert case["frames"].dtype == np.uint8
        assert case["group"] == "real" and case["caption"]
        assert np.linalg.norm(np.subtract(*case["points"])) >= 70
        assert all(0 <= v < 256 for point in case["points"] for v in point)
        assert len(set(case["nominal_seconds"])) == 8


def test_missing_video_is_explicit(tmp_path, monkeypatch):
    monkeypatch.delenv("HY_REAL_6321", raising=False)
    with pytest.raises(FileNotFoundError, match="HY_REAL_6321"):
        module.real_cases(tmp_path)


def test_invalid_sample_indices(tmp_path):
    with pytest.raises(ValueError):
        module.decode_frames(tmp_path / "unused", 0, (0,) * 8)
