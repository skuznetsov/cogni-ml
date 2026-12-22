"""Focused checks for rejection receipt matching."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hy_box_marked_rejection_score as score


def test_receipts(tmp_path):
    seed = tmp_path / "seed9017"
    trials = tmp_path / "trials" / "seed9017"
    trials.mkdir(parents=True)
    axes = np.eye(128, 8, dtype=np.float32)
    np.save(trials / "rejected_axes.npy", axes)
    run = dict(seed=9017, source="source", history="history", noise="noise", arms={})
    for op in score.EDITS:
        (seed / op).mkdir(parents=True)
        case = dict(
            source="source",
            history="history",
            noise="noise",
            sha256=op,
            commands=["left"] * 8,
        )
        (seed / op / "case.json").write_text(json.dumps(case))
        run["arms"][op] = dict(
            noise="noise",
            sha256=op,
            commands=case["commands"],
            steps=[dict(sha256="prefix")] * 2 + [dict(sha256=op)] * 6,
        )
        inj = {str(i): dict(donor="donor", injected_sha256=str(i)) for i in (1, 2)}
        if op != "step12":
            inj["3"] = dict(
                donor="donor",
                strength=0.875,
                input_sha256="input",
                full_sha256="full",
                injected_sha256=op,
                unfiltered_sha256="frac8750",
                relative_coordinate_error=0.001,
            )
        if op == "reject":
            inj["3"]["rejection"] = dict(
                rank=8,
                sha256=hashlib.sha256(axes.tobytes()).hexdigest(),
                held_out=9017,
                training={"35161": "a", "52489": "b"},
            )
        (trials / f"{op}.json").write_text(
            json.dumps(dict(basis="basis", injections=inj))
        )
    (trials / "run.json").write_text(json.dumps(run))
    score.check_receipts(tmp_path, 9017)
    run["arms"]["reject"]["steps"][0] = dict(sha256="wrong")
    (trials / "run.json").write_text(json.dumps(run))
    with pytest.raises(ValueError, match="Euler prefix"):
        score.check_receipts(tmp_path, 9017)
    run["arms"]["reject"]["steps"][0] = dict(sha256="prefix")
    (trials / "run.json").write_text(json.dumps(run))
    path = trials / "reject.json"
    record = json.loads(path.read_text())
    for field, value in (
        ("input_sha256", "bad"),
        ("unfiltered_sha256", "bad"),
        ("injected_sha256", "frac8750"),
        ("relative_coordinate_error", float("nan")),
    ):
        old = record["injections"]["3"][field]
        record["injections"]["3"][field] = value
        path.write_text(json.dumps(record))
        with pytest.raises(ValueError):
            score.check_receipts(tmp_path, 9017)
        record["injections"]["3"][field] = old
    record["injections"]["3"]["rejection"]["training"]["9017"] = "c"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="basis or split"):
        score.check_receipts(tmp_path, 9017)
