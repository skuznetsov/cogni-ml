"""Challenge the rotation readout by projecting out spatially uniform motion."""

import argparse
import json
from pathlib import Path

import numpy as np

from hy_contact_probe import inputs
from hy_contact_score import higher_wins
from hy_pivot_score import audit
from hy_rotation_probe import geometry
from hy_rotation_score import STREAMS, basis, fields


def residual_match(gram, observed, templates, start):
    """Remove the same translation subspace from data and each template.

    A separate uniform 2D shift is allowed for each input drag axis, block and
    stream. Fit across sites and feature channels, never independently per site.
    """
    motion = np.stack([observed, *templates])
    # Gram of the two translation vectors concatenated over all common sites.
    region = slice(start, start + 2)
    q = gram[..., region, region].sum(axis=-3)
    cross = np.einsum(
        "...quc,rqci->...rui", gram[..., region, :], motion, optimize=True
    )
    fit = np.linalg.solve(q[..., None, :, :], cross)
    coeff = np.broadcast_to(motion, (*fit.shape[:-3], *motion.shape)).copy()
    coeff[..., region, :] -= fit[..., None, :, :]
    norm = np.einsum("...rqci,...qcd,...rqdi->...r", coeff, gram, coeff, optimize=True)
    if not (norm > 0).all():
        raise ValueError("Zero residual energy")
    dot = np.einsum(
        "...qci,...qcd,...rqdi->...r",
        coeff[..., 0, :, :, :],
        gram,
        coeff[..., 1:, :, :, :],
        optimize=True,
    )
    return dot / np.sqrt(norm[..., 0:1] * norm[..., 1:])


def run(root):
    jobs = {k: job for k, job, _ in inputs(root)}
    rows = json.loads((root / "labels.json").read_text())
    audit([r | jobs[r["key"]] for r in rows], jobs)
    result = {}
    for key, job in jobs.items():
        p, g, _, keep = geometry(job)
        with np.load(root / "maps" / (key + ".npz")) as a:
            if a["key"].item() != key or not np.array_equal(a["keep"], keep):
                raise ValueError("Mismatched observation")
            gram = a["gram"].astype(float)
            steps = a["steps"]
        gram[:, :, ~keep] = 0
        J, omega, _ = fields(p, g, steps)
        analytic = basis(0) @ J
        calibrated = np.stack([basis(4 + i, 1) * omega[i] for i in range(2)])
        result[key] = {}
        for start, templates, suffix in [
            (0, analytic, ""),
            (6, calibrated, "_calibrated"),
        ]:
            scores = residual_match(gram, basis(2), templates, start).mean(0)
            for idx, name in enumerate(STREAMS):
                result[key][name + suffix] = scores[idx].tolist()
    verdicts = {r["id"]: result[r["key"]] for r in rows}
    report = higher_wins(rows, verdicts)
    (root / "residual.json").write_text(
        json.dumps(dict(summary=report, verdicts=verdicts), indent=2, allow_nan=False)
        + "\n"
    )
    for group, methods in report.items():
        print(
            group,
            *(f"{k}={v.get('both', '-')}/{v['wins']}" for k, v in methods.items()),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
