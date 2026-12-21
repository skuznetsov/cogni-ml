import numpy as np

from hy_box_panel import JOINTS, render
from hy_box_probe import SEEDS, digest
from hy_box_release_score import both_b, driver_ok, latent_score, sites


def fixture():
    rng = np.random.default_rng(33)
    z = rng.standard_normal((12, 16, 16, 32)).astype(np.float32)
    rows = [
        dict(image=digest(render(layout, joint)), seed=SEEDS[layout])
        for layout in range(4)
        for joint in JOINTS
    ]
    return rows, z


def test_known_translation():
    rows, z = fixture()
    terminal = np.repeat(z[:, None], 4, axis=1)
    terminal[:, 1] = np.roll(z, 2, axis=2)
    result = latent_score(rows, z, terminal)
    push = [r for r in result if r["command"] == 64]
    assert all(r["neutral_b_survives"] and r["a_ok"] and r["b_ok"] for r in push)
    assert all(r["direction"] == {"b1": "right", "b2": "right"} for r in push)
    assert all(r["marks_passed"] for r in push)


def test_destroyed_neutral_cannot_certify_motion():
    rows, z = fixture()
    terminal = np.repeat(z[:, None], 4, axis=1)
    terminal[:, 0] = 0
    result = latent_score(rows, z, terminal)
    assert not any(r["neutral_b_survives"] or r["marks_passed"] for r in result)
    assert result[0]["direction"] == {"b1": "untracked", "b2": "untracked"}


def test_b_requires_both_sites_and_margin():
    _, z = fixture()
    match = sites(z[0], np.roll(z[0], -1, axis=1))
    assert both_b(match, -32)
    assert driver_ok(match, -32)
    match["b2"]["margin"] = 0.01
    assert not both_b(match, -32)


def test_half_token_target_allows_two_nearest_offsets():
    _, z = fixture()
    for dx in (-2, -3):
        assert both_b(sites(z[0], np.roll(z[0], dx, axis=1)), -80)
    assert not both_b(sites(z[0], np.roll(z[0], -1, axis=1)), -80)


def test_rigid_actuation_requires_the_pin_and_the_width():
    from hy_box_release_score import actuator

    paired = dict(stable=True, grip=True, witness=True, tracks={"camera": [0, 0, 1]})
    edge = {"left_pin": [-32, 0, 0.9]}
    old, translated = {"left": [96, 255]}, {"left": [64, 223]}
    assert actuator(paired, edge, old, translated, -32)["consistent"]
    assert not actuator(paired, edge, old, {"left": [64, 255]}, -32)["consistent"]
    edge["left_pin"] = [0, 0, 0.9]
    assert not actuator(paired, edge, old, translated, -32)["consistent"]
    edge["left_pin"] = [-32, 0, -1]
    assert not actuator(paired, edge, old, translated, -32)["consistent"]
    assert not actuator(paired, edge, old, {"left": None}, -32)["consistent"]
