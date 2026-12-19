"""Synthetic controls for the marked-scene evaluator."""
import importlib.util
from pathlib import Path

import numpy as np

SPEC = importlib.util.spec_from_file_location(
    "marked_score", Path(__file__).resolve().parents[1] / "scripts/qwen_image21_marked_score.py")
score = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(score)


def scene():
    shape = (192, 192, 3)
    clear = np.full(shape, 0.7)
    fixed = np.zeros(shape)
    fixed[:, :120, 1] = 1
    fixed[20:30, 130:150, 0] = 1
    marks = np.zeros(shape)
    ma, mb = np.zeros(shape), np.zeros(shape)
    a, b = clear.copy(), clear.copy()
    for image, mask, x in ((a, ma, 35), (b, mb, 110)):
        mask[70:100, x:x+30, 2] = 1
        image[70:100, x:x+30] = [0.12, 0.22, 0.23]
        for i in range(3):
            y = 73 + 8*i
            image[y:y+5, x+10:x+15] = np.eye(3)[i] * 0.85
            if image is b:
                marks[y:y+5, x+10:x+15, i] = 1
        mask[105:115, x-5:x+10, 0] = 1
        mask[105:115, x+10:x+25, 1] = 1
        for channel in (0, 1):
            image[mask[..., channel] > 0] -= 0.2
    return a, b, clear, ma, mb, marks, fixed


def evaluate(candidate, s):
    a, b, clear, ma, mb, marks, fixed = s
    return score.score(a, b, clear, candidate, ma, mb, marks, fixed)


def test_target_and_stale_controls():
    s = scene()
    good = evaluate(s[1], s)
    assert good["passes"]["all"]
    assert good["marks"]["recall"] == 1
    assert all(r["soft_iou"] == 1 for r in good["receivers"].values())
    stale = evaluate(s[0], s)
    assert not stale["passes"]["old_shadow"]
    assert not stale["passes"]["new_shadow"]
    assert not stale["passes"]["all"]


def test_deleted_and_duplicate_marks():
    s = scene()
    b = s[1].copy()
    b[73:78, 120:125] = [0.12, 0.22, 0.23]
    deleted = evaluate(b, s)
    assert deleted["marks"]["recall"] == 2 / 3
    assert not deleted["passes"]["detail"]
    b = s[1].copy()
    b[140:145, 140:145] = [0.85, 0, 0]
    duplicate = evaluate(b, s)
    assert duplicate["marks"]["spurious_count"] == 1
    assert not duplicate["passes"]["detail"]


def test_missing_receiver_and_occlusion():
    s = scene()
    b = s[1].copy()
    b[..., :][s[4][..., 1] > 0] = s[2][s[4][..., 1] > 0]
    missing = evaluate(b, s)
    assert missing["receivers"]["table"]["strength_ratio"] == 0
    assert not missing["passes"]["new_shadow"]
    # A fully occluded mark cannot be scored as a deletion.
    a, b, clear, ma, mb, marks, fixed = s
    fixed[81:86, 120:125, 0] = 1
    b = b.copy()
    b[81:86, 120:125] = [0.7, 0.7, 0.7]
    occluded = evaluate(b, (a, b, clear, ma, mb, marks, fixed))
    assert not occluded["marks"]["per_color"]["green"]["eligible"]
    assert occluded["marks"]["recall"] == 1


def test_run_reads_only_test_rows(tmp_path):
    import json
    from PIL import Image

    a, b, clear, ma, mb, marks, fixed = scene()
    png = tmp_path / "png" / "qwen"
    masks = tmp_path / "masks"
    png.mkdir(parents=True)
    masks.mkdir()
    (tmp_path / "rows.json").write_text(json.dumps([
        {"key": "unused", "split": "train"},
        {"key": "t00", "split": "test", "dx": 75, "dy": 0, "b": {"x": 125, "y": 85}},
    ]))

    def save(path, array):
        Image.fromarray(np.rint(array * 255).astype(np.uint8)).save(path)

    (tmp_path / "oracle").mkdir()
    save(tmp_path / "oracle" / "t00_b.png", b)
    for name, array in dict(a=a, b=b, clear=clear, shift=a, geometry=b, residual=b, context=b).items():
        save(png / f"t00_{name}.png", array)
    for name, array in dict(a=ma, b=mb, marks=marks, fixed=fixed).items():
        save(masks / f"t00_{name}.png", array)
    result = score.run(tmp_path, "qwen")
    assert list(result["cases"]) == ["t00"]
    assert result["pooled"]["b"]["passes"]["all"] == 1
    assert result["pooled"]["a"]["passes"]["all"] == 0
    json.dumps(result, allow_nan=False)


def test_wood_grain_is_not_a_red_mark():
    wood = np.full((32, 32, 3), [178., 122., 83.]) / 255
    assert not score.detect_marks(wood, np.ones(wood.shape[:2], bool))["red"]


def test_lost_or_inverted_engraving():
    raw = np.full((192, 192, 3), 0.45)
    flat = raw.copy()
    raw[40:66:2, 30:32] += 0.2
    p = {"x": 51, "y": 53}
    assert np.isclose(score.engraving_gain(raw, raw, p), 1)
    assert np.isclose(score.engraving_gain(flat, raw, p), 0)
    assert np.isclose(score.engraving_gain(1 - raw, raw, p), -1)
