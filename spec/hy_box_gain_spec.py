"""Check the third-step intervention independently of a full MPS run."""

import numpy as np
import pytest
import torch

import hy_box_gain as exp


def fixture():
    x = np.zeros((1024, 4), np.float32)
    donor, target = x.copy(), x.copy()
    donor[:, 0] = 1
    target[:, 2] = 0.25
    target[:, 3] = 2  # Outside the learned subspace.
    basis = np.eye(4, dtype=np.float32)[:, :3]
    edit, norm = exp.fixed.measured_swap(x, donor, target, basis)
    step = dict(
        input_sha256=exp.model.digest(x.tobytes()),
        injected_sha256=exp.model.tensor_hash(edit),
    )
    reference = dict(norm_match=norm, injections={"live": {"3": step}})
    return x, donor, target, basis, reference


def test_unit_gain_excludes_both_nominal_fraction_and_norm_matching():
    x, donor, target, basis, reference = fixture()
    unit, size, replay = exp.unit_swap(x, donor, target, basis, reference)
    assert unit.dtype == torch.bfloat16
    assert torch.all(unit[:, 2] == 0.25)
    assert torch.count_nonzero(unit) == len(x)
    assert replay["gain"] == 3.5 and replay["norm"] == 28 and size == 8


@pytest.mark.parametrize("fault", ["target", "input", "gain", "nan", "hash", "norm"])
def test_reject_wrong_amplified_control(fault):
    x, donor, target, basis, reference = fixture()
    if fault == "target":
        target[:, 2] *= -1
    elif fault == "input":
        x[:, 1] += 1
    elif fault == "gain":
        reference["norm_match"]["gain"] = 0.875
    elif fault == "nan":
        reference["norm_match"]["gain"] = np.nan
    elif fault == "hash":
        reference["injections"]["live"]["3"]["injected_sha256"] = "stale"
    else:
        reference["norm_match"]["measured_norm"] += 0.1
    with pytest.raises(ValueError):
        exp.unit_swap(x, donor, target, basis, reference)


def test_zero_is_identity_and_still_checks_the_live_input(monkeypatch):
    x, _, _, _, reference = fixture()
    img = torch.from_numpy(x).bfloat16().unsqueeze(0)
    monkeypatch.setattr(exp.transfer, "SHAPE", tuple(img.shape))
    probe = exp.Gain(None, None, None, None, None)
    probe.seed, probe.name, probe.step = 9017, "zero", 3
    probe.reference, probe.edits, probe.stats = reference, {"zero": {}}, {"updates": {}}
    assert probe.after(39, img, None, None, None, None) is img
    assert probe.stats["updates"]["zero"] == {"gain": 0.0, "norm": 0.0}
    step = probe.edits["zero"][3]
    assert step["injected_sha256"] == step["input_sha256"]
    with pytest.raises(ValueError, match="Unpaired"):
        probe.after(39, img + 1, None, None, None, None)
    probe.step = 4
    later = img + 1
    assert probe.after(39, later, None, None, None, None) is later
