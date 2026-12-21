import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from hy_box_motion_readout import Template, decoded_x, features, metrics


def test_template_recovers_translated_reference_patch():
    rng = np.random.default_rng(91)
    ref = rng.normal(size=(30, 9, 16, 32)).astype(np.float32)
    ref[-5:] = ref[-1]
    grid = np.stack([np.roll(ref[-1], shift, axis=1) for shift in ([0, 2, -2] * 10)])
    x, y, score = Template(ref).track(grid)
    assert np.allclose(x[:3], [0, 64, -64], atol=0.2)
    assert np.all(y == 0)
    assert np.allclose(score, 1)


def test_path_metrics_distinguish_reversal_and_stop():
    x = np.array([0.0, -10.0, 20.0, 20.0])
    f = features(x, "right")
    assert f["wrong_way_px"] == 10
    assert f["end_speed_px_frame"] == 0
    assert features(x, "left")["backtrack_px"] == 30
    m = metrics(x + 100, x + 7, "right")
    assert m["position_rmse_px"] == 0
    assert m["velocity_rmse_px_frame"] == 0


def test_decoded_bins_require_majority(tmp_path):
    path = tmp_path / "motion.json"
    rows = [{"table_center": [i, 0]} for i in range(120)]
    rows[4:7] = [{"table_center": None}] * 3
    path.write_text(json.dumps({"frames": rows}))
    x = decoded_x(path)
    assert len(x) == 30
    assert x[0] == 1.5
    assert np.isnan(x[1])


def test_reject_invalid_grids():
    template = Template(np.zeros((30, 9, 16, 32)))
    with pytest.raises(ValueError):
        template.track(np.zeros((1,)))
    with pytest.raises(ValueError):
        template.track(np.full((30, 9, 16, 32), np.nan))
