"""Geometric and information-boundary tests for the tabletop multiview probe."""

import copy
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import qwen_image21_landmarks as lm  # noqa: E402


def test_box_orientation_and_occlusion():
    points = lm.cuboid([1.7, 0.8])
    pose = np.array([0, 0, 0, 360, 640, 160.0])
    uv = lm.project(points, pose, 1000)
    np.testing.assert_allclose(uv[:4].mean(0), [360, 640])
    assert uv[0, 0] < uv[1, 0] and uv[0, 1] < uv[2, 1]
    assert lm.visibility("box", points, pose, 1000).tolist() == [True] * 4 + [False] * 4
    assert not lm.visibility("box", points, pose + [0, 0, 0, 1200, 0, 0], 1000).any()


def test_interpolate_wraps_and_preserves_rotation():
    a = np.array([170, 10, 0, 330, 650, 96.0])
    b = np.array([-170, 10, 0, 390, 630, 96.0])
    mid = lm.interpolate(a, b, 0.5)
    assert abs(abs(mid[0]) - 180) < 1e-6
    np.testing.assert_allclose(mid[3:], [360, 640, 96])
    np.testing.assert_allclose(lm.matrix(mid).T @ lm.matrix(mid), np.eye(3), atol=1e-10)


def test_synthetic_structure_and_pose():
    xyz = lm.cuboid([1.81, 0.87])
    train = {}
    for i, yaw in enumerate([-62, -35, -12, 18, 42, 65]):
        p = np.array([yaw, 12 + i * 2, i - 3, 345 + i * 4, 500 + i * 20, 135 + i * 4])
        xy = lm.project(xyz, p, 1000)
        vis = lm.visibility("box", xyz, p, 1000)
        train[21, i] = {
            "points": {
                n: v.tolist() if ok else None
                for n, v, ok in zip(lm.NAMES["box"], xy, vis)
            }
        }
    fit = lm.fit("box", train, 1000)
    np.testing.assert_allclose(fit["xyz"], xyz, atol=0.002)
    assert fit["median_px"] < 0.02


def test_whole_frame_and_leave_one_out_guards():
    for obj in lm.NAMES:
        raw = lm.load(obj)
        fit_rows, target = lm.split(obj, raw)
        assert not fit_rows.keys() & target.keys()
        assert {k[0] for k in target} == {21, 22}
        fit = lm.fit(obj, fit_rows, 1000)
        pred = lm.blind(obj, fit, fit_rows, tuple(target), 1000)
        attacked = copy.deepcopy(raw)
        for k in target:
            attacked[k] = {
                "points": {n: [-50000, 30000] for n in lm.NAMES[obj]},
                "yaw": -42,
                "scale": 1,
            }
        train2, test2 = lm.split(obj, attacked)
        assert train2 == fit_rows
        assert lm.blind(obj, fit, train2, tuple(test2), 1000) == pred
        assert set(pred) == set(target)
        key = next(
            k
            for k in target
            if np.isfinite(lm.coords(obj, target[k])).all(1).sum() >= 4
        )
        pts = lm.coords(obj, target[key])
        j = np.where(np.isfinite(pts[:, 0]))[0][0]
        a = lm.conditional(fit["xyz"], pred[key], pts, j, 1000)
        pts[j] = [1e7, 1e7]
        b = lm.conditional(fit["xyz"], pred[key], pts, j, 1000)
        np.testing.assert_array_equal(a, b)


def test_affine_face_completion_and_confusion():
    xyz = lm.cuboid([2, 0.8])
    pts = xyz[:, :2] * [120.0, 110.0] + xyz[:, 2:] * [11, 25] + [250, 610]
    for j in range(8):
        observed = pts.copy()
        observed[j] = np.nan
        np.testing.assert_allclose(lm.parallelogram(observed, j), pts[j])
    row = {"visible": True, "near": False, "layered": False, "errors": {}}
    metrics = lm.aggregate([{**row, "truth": t} for t in ("?", None, None, [21, 32])])
    assert metrics["visible"]["n"] == 3
    assert metrics["visible"]["hidden_recall"] == 0
    assert metrics["near"]["hidden_recall"] == 1
    assert metrics["layered"]["visible_recall"] == 0


def test_other_object_cannot_leak_held_frame():
    other_train = lm.split("ninja", lm.load("ninja"))[0]
    target = lm.split("box", lm.load("box"))[1]
    queries = tuple(target)
    original = lm.layer_context("box", other_train, queries, 1000)
    assert (21, 56) in original
    attacked = copy.deepcopy(other_train)
    for k in queries:
        attacked[k] = {"points": None}
    after = lm.layer_context("box", attacked, queries, 1000)
    assert original.keys() == after.keys()
    for k, (name, xyz, pose, bracket) in original.items():
        assert (k[0], bracket[0]) not in target and (k[0], bracket[1]) not in target
        assert bracket[0] < k[1] < bracket[1]
        assert name == after[k][0] and bracket == after[k][3]
        np.testing.assert_array_equal(xyz, after[k][1])
        np.testing.assert_array_equal(pose, after[k][2])


def test_silhouette_and_depth_order():
    pose = np.array([0, 0, 0, 360, 640, 100.0])
    assert lm.contains(
        "box", lm.cuboid([1.8, 0.8]), pose, 1000, [[360.0, 640.0], [20.0, 40.0]]
    ).tolist() == [True, False]
    assert lm.contains(
        "ninja", np.zeros((5, 3)), pose, 1000, [[360.0, 640.0], [20.0, 40.0]]
    ).tolist() == [True, False]


def test_references_are_real_observations_and_all_points_are_tested():
    for obj in lm.NAMES:
        train, held = lm.split(obj, lm.load(obj))
        fit = lm.fit(obj, train, 1000)
        frames, groups = lm.evaluate(obj, fit, train, held, 1000, with_anchors=False)
        for name in lm.NAMES[obj]:
            assert groups[name]["uv"]["n"] > 0
        for fr in frames:
            for n, row in fr["points"].items():
                refs = row["sources"]
                assert len(refs) == 2 and refs[0]["angle_deg"] <= refs[1]["angle_deg"]
                for v in refs:
                    k = v["clip"], v["i"]
                    assert k in fit["poses"] and k not in held
                    assert v["xy"] == train[k]["points"][n] and isinstance(
                        v["xy"], list
                    )


def test_synthetic_ninja_depth_from_coincident_start():
    xyz = np.array(
        [
            [0, 0, 0],
            [0.9, -0.7, 1.28],
            [-1.35, 2.45, 0.98],
            [-1.4, 1.1, -1.36],
            [0.65, 1.23, -1.21],
        ]
    )
    rows = {}
    for i, yaw in enumerate([-130, -70, -20, 0, 25, 60, 100, 160]):
        p = np.array([yaw, 20.0, 0.0, 340.0 + i * 4, 500.0 + i * 15, 102.0 + i])
        xy = lm.project(xyz, p, 1000)
        rows[21, i] = {
            "yaw": yaw,
            "scale": p[-1],
            "points": dict(zip(lm.NAMES["ninja"], xy.tolist())),
        }
    result = lm.fit("ninja", rows, 1000)
    np.testing.assert_allclose(result["xyz"], xyz, atol=0.002)
    assert result["median_px"] < 0.02
