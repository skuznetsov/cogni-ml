"""CPU controls for shifted context scoring."""

import json

import cv2
import numpy as np
import pytest

import hy_box_context_score as score


def scene(color="red", dx=0, camera=0):
    rng = np.random.default_rng(813)
    gray = (
        cv2.GaussianBlur(
            rng.normal(125, 35, (288, 512)).astype(np.float32), (3, 3), 0.8
        )
        .clip(0, 255)
        .astype(np.uint8)
    )
    im = np.repeat(gray[..., None], 3, axis=2)
    rgb = (205, 35, 20) if color == "red" else (25, 65, 210)
    top = (225, 70, 55) if color == "red" else (55, 95, 225)
    shift = np.array([100 + dx, 0])
    for pts, c in [
        ([(198, 115), (218, 80), (308, 85), (297, 120)], top),
        ([(297, 120), (308, 85), (306, 170), (295, 207)], rgb),
        ([(198, 115), (297, 120), (295, 207), (201, 201)], rgb),
    ]:
        cv2.fillConvexPoly(im, (np.array(pts) + shift).astype(np.int32), c)
    x = 347 + dx
    if color == "red":
        cv2.rectangle(im, (x - 9, 135), (x + 8, 187), (195,) * 3, -1)
        cv2.rectangle(im, (x - 28, 153), (x + 28, 170), (195,) * 3, -1)
    else:
        cv2.circle(im, (x, 161), 27, (195,) * 3, -1)
        cv2.circle(im, (x, 161), 14, rgb, -1)
    if camera:
        im = cv2.warpAffine(
            im,
            np.float32([[1, 0, camera], [0, 1, 0]]),
            (512, 288),
            borderMode=cv2.BORDER_REFLECT,
        )
    return im


def test_shifted_registration_and_marks():
    sources = {c: scene(c) for c in ("red", "blue")}
    shapes = score.templates(sources)
    for color, shape in (("red", "plus"), ("blue", "ring")):
        rows, _ = score.measure(
            sources[color], [scene(color), scene(color, 20, 7)], shapes, color
        )
        assert all(r["reason"] is None for r in rows)
        assert [r["prints"][0]["shape"] for r in rows] == [shape, shape]
        assert rows[1]["table_xy"][0] - rows[0]["table_xy"][0] == pytest.approx(
            20, abs=1.5
        )
        assert all(r["expected_color"] for r in rows)
        centers = score.mark_track(rows, shape)
        assert centers[1]["table_xy"][0] - centers[0]["table_xy"][0] == pytest.approx(
            20, abs=1.5
        )
        assert score.mark_track(rows, "other")[0]["table_xy"] is None
        rows[0]["table_xy"] = None
        assert score.mark_track(rows, shape)[0]["table_xy"] is None
    json.dumps(rows, allow_nan=False)


def test_common_windows_do_not_bridge_censoring():
    rows = {
        op: [dict(table_xy=[i + j, 0]) for i in range(30)]
        for j, op in enumerate(score.OPS)
    }
    rows["context"][15]["table_xy"] = None
    result = score.matched_motion(rows)
    assert 15 not in result["common_frames"]
    assert result["velocity_end_frames"] == [12, 13, 14, 28, 29]
    assert result["operations"]["context"]["velocity_rmse_px_s"] == 0
    assert result["operations"]["context"]["path_rmse_px"] == 0


def test_censored_initial_and_missing_print():
    rows = {op: [dict(table_xy=None) for _ in range(20)] for op in score.OPS}
    assert score.matched_motion(rows)["operations"] == {}
    source = scene()
    blank = np.full_like(source, 125)
    measured, _ = score.measure(
        source, [blank], score.templates({"red": source, "blue": scene("blue")}), "red"
    )
    assert measured[0]["reason"] == "missing"
    assert measured[0]["prints"] == []
    assert measured[0]["table_xy"] is None


def test_pairing_rejects_changed_schedule():
    plain = dict(
        command="right",
        history="r",
        source="r",
        noise="n",
        commands=["right"] * 8,
        injections=[1, 2, 3],
        third_strength=0.875,
    )
    donor = dict(command="left", history="b", source="b", noise="n")
    cases = dict(donor=donor, plain=plain, context=dict(plain))
    inputs = dict.fromkeys(score.OPS, ("n", "c", "s"))
    score.check_pairing(35161, cases, inputs)
    with pytest.raises(ValueError, match="donor pairing"):
        score.check_pairing(9017, cases, inputs)
    cases["context"]["injections"] = [1, 2]
    with pytest.raises(ValueError, match="schedule"):
        score.check_pairing(35161, cases, inputs)


def test_duplicate_components_censor_track_and_background():
    source = scene()
    blue = scene("blue")
    # Place a second copy well clear of the shifted source.
    duplicate = source.copy()
    left = scene(dx=-170)
    duplicate[:, :250] = left[:, :250]
    rows, box = score.measure(
        source, [duplicate], score.templates({"red": source, "blue": blue}), "red"
    )
    assert rows[0]["duplicate_component"]
    assert rows[0]["table_xy"] is None
    assert score.background(source, [duplicate], rows, box) == [None]


def test_narrow_side_print_is_separate_from_duplicate_box_and_front_print():
    source = scene()
    extra = source.copy()
    cv2.rectangle(extra, (399, 133), (402, 156), (155, 140, 138), -1)
    background = source.copy()
    cv2.rectangle(background, (410, 133), (413, 156), (155, 140, 138), -1)
    rows, _ = score.measure(
        source,
        [source, extra, background],
        score.templates({"red": source, "blue": scene("blue")}),
        "red",
    )
    assert [bool(r["narrow_marks"]) for r in rows] == [False, True, False]
    assert rows[1]["narrow_marks"] == [[399, 133, 4, 24]]
    assert all(r["table_xy"] is not None for r in rows)
    assert all(not r["duplicate_component"] and not r["multiple_prints"] for r in rows)


def test_intervention_audit_recomputes_gap_and_checks_prefix():
    def run(color, ops):
        arms = {
            op: dict(
                steps=[dict(sha256=d) for d in ["x2", "x3", *range(4, 9), op]],
                sha256=op,
            )
            for op in ops
        }
        return dict(seed=9017, noise="n", history=color, source=color, arms=arms)

    blue = run("blue", ["donor"])
    red = run("red", ["plain", "context"])
    cases = {
        op: dict(record, sha256=op) for record in (red, blue) for op in record["arms"]
    }
    probe = dict(
        seed=9017,
        euler_prefix={"1": "x2", "2": "x3"},
        x3="x3",
        injections={
            op: {"1": "p1", "2": "p2", "3": dict(input_sha256="X", injected_sha256=op)}
            for op in red["arms"]
        },
        norm_match=dict(
            plain_norm=101.0,
            context_norm=101.001,
            control_sha256="plain",
            relative_gap=0,
        ),
    )
    assert score.audit_intervention(probe, blue, red, cases) == probe["norm_match"]
    probe["norm_match"]["context_norm"] = 103.0
    with pytest.raises(ValueError, match="third-step"):
        score.audit_intervention(probe, blue, red, cases)
    probe["norm_match"]["context_norm"] = 101.0
    red["arms"]["context"]["steps"][1]["sha256"] = "other"
    with pytest.raises(ValueError, match="prefix"):
        score.audit_intervention(probe, blue, red, cases)
