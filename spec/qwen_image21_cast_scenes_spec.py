"""Checks for controlled cast-shadow pairs."""
import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image

SOURCE = Path(__file__).resolve().parents[1] / "scripts" / "qwen_image21_cast_scenes.py"
SPEC = importlib.util.spec_from_file_location("cast_scenes", SOURCE)
cast = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cast)


def test_pair_invariants(tmp_path):
    rows = cast.generate(tmp_path, counts=(4, 2, 2))
    assert len(rows) == len({r["key"] for r in rows}) == 16
    assert json.loads((tmp_path / "rows.json").read_text()) == rows
    assert [sum(r["split"] == split for r in rows) for split in ("train", "val", "test")] == [8, 4, 4]
    for a, b in zip(rows[::2], rows[1::2]):
        assert a["pair"] == b["pair"]
        assert a["offset"] == b["offset"]
        assert a["radius"] == b["radius"]
        assert abs(a["center"][1] - b["center"][1]) > 35
        def load(folder, row, kind):
            return np.array(Image.open(tmp_path / folder / f"{row['key']}_{kind}.png"))
        receiver = load("masks", a, "receiver") > 0
        assert np.array_equal(receiver, load("masks", b, "receiver") > 0)
        clean_a, clean_b = (load("frames", r, "clean") for r in (a, b))
        assert np.array_equal(clean_a[receiver], clean_b[receiver])
        shadows = []
        for r, clean in ((a, clean_a), (b, clean_b)):
            shadow = load("masks", r, "shadow")
            lit = load("frames", r, "lit")
            assert shadow.max() == 255
            assert np.all(shadow[~receiver] == 0)
            assert np.array_equal(lit[~receiver], clean[~receiver])
            assert np.any(lit[receiver] < clean[receiver])
            yy, xx = np.mgrid[:192, :192]
            centroid = np.array([(xx * shadow).sum(), (yy * shadow).sum()]) / shadow.sum()
            assert np.linalg.norm(centroid - (np.array(r["center"]) + r["offset"])) < 6
            shadows.append(shadow)
        assert not np.any((shadows[0] > 0) & (shadows[1] > 0))


def test_mirror_is_exact():
    scene, centers = cast.make_scene(np.random.default_rng(12))
    scene["mirror"] = False
    original = cast.render(scene, centers[0])
    scene["mirror"] = True
    reflected = cast.render(scene, centers[0])
    for a, b in zip(original, reflected):
        assert np.array_equal(np.asarray(a)[:, ::-1], np.asarray(b))
