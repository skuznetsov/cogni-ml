"""Match signed HyNomas drag responses to candidate rigid rotation fields."""

import argparse
import json
from pathlib import Path

import numpy as np

from hy_contact_probe import inputs
from hy_contact_score import higher_wins
from hy_pivot_score import audit
from hy_rotation_probe import BLOCKS, GRID, geometry, interventions

STREAMS = ("attention", "ffn")


def perp(a):
    return np.stack((-a[..., 1], a[..., 0]), -1)


def fields(p, g, steps):
    """Angular velocity induced by the tangential component of each local drag."""
    lever = g - p
    omega = perp(lever) * steps / (lever**2).sum(-1, keepdims=True)
    rotation = perp(GRID[None] - p[:, None])
    return rotation[..., None] * omega[:, None, None], omega, rotation


def dot(gram, a, b):
    """Signed inner product over the shared sites, feature channels and input axes."""
    return np.einsum("...qcd,qci,qdi->...", gram, a, b, optimize=True)


def cosine(gram, a, b):
    numerator = dot(gram, a, b)
    denominator = np.sqrt(dot(gram, a, a) * dot(gram, b, b))
    if not np.all(denominator > 0):
        raise ValueError("No direction for zero-energy observation")
    result = numerator / denominator
    if not np.isfinite(result).all() or np.max(np.abs(result)) > 1.00002:
        raise ValueError("Invalid cosine")
    return result


def match(gram, observed, templates):
    return np.stack([cosine(gram, observed, t) for t in templates], -1)


def basis(start, n=2):
    return np.broadcast_to(np.eye(8)[:, start : start + n], (64, 8, n))


def display_flow(gram, keep):
    """Regularized screen-space estimates for display only, equally weighted blocks."""
    g = gram[..., :2, :2]
    scale = np.trace(g, axis1=-2, axis2=-1)
    a = g + (0.005 * scale[..., None, None] + 1e-30) * np.eye(2)
    flow = np.linalg.solve(a, gram[..., :2, 2:4])
    flow[:, :, ~keep] = 0
    rms = np.sqrt(np.mean(flow[:, :, keep] ** 2, axis=(2, 3, 4)))
    flow /= np.maximum(rms, 1e-30)[:, :, None, None, None]
    return flow.mean(0).transpose(0, 3, 1, 2)


def readout(gram, job, keep, steps):
    p, g, _, region = geometry(job)
    if (
        gram.shape != (BLOCKS, 2, 64, 8, 8)
        or not np.isfinite(gram).all()
        or keep.dtype != np.bool_
        or not np.array_equal(keep, region)
        or steps.shape != (2,)
        or not np.all((steps > 0) & (steps <= 1))
        or not np.allclose(gram, gram.swapaxes(-1, -2), rtol=1e-5, atol=1e-8)
    ):
        raise ValueError("Invalid signed observation")
    gram = gram.astype(float)
    flow = display_flow(gram, keep)
    gram[:, :, ~keep] = 0
    J, omega, rotation = fields(p, g, steps)
    clean, drag, translated = basis(0), basis(2), basis(6)
    template = clean @ J
    propagated = np.stack([basis(4 + i, 1) * omega[i] for i in range(2)])
    orthogonal = clean @ perp(J.swapaxes(-2, -1)).swapaxes(-2, -1)
    primary = match(gram, drag, template)
    variants = {
        "": primary,
        "_calibrated": match(gram, drag, propagated),
        "_orthogonal": match(gram, drag, orthogonal),
        "_translation_only": match(gram, translated * steps, template),
    }
    # Test the sign and origin of a known rotation without providing the grab
    # lever to the readout. Both positive angles use the same screen convention.
    rotations = clean @ rotation[..., None]
    positive = np.stack([match(gram, basis(4 + i, 1), rotations) for i in range(2)], -2)
    translation = np.stack(
        [cosine(gram, drag, a * steps) for a in (clean, translated)], -1
    )
    return dict(
        keep=keep.tolist(),
        flow={name: flow[i].tolist() for i, name in enumerate(STREAMS)},
        fields=J.transpose(0, 3, 1, 2).tolist(),
        scores={
            name + suffix: value.mean(0)[i].tolist()
            for suffix, value in variants.items()
            for i, name in enumerate(STREAMS)
        },
        profile={name: primary[:, i].T.tolist() for i, name in enumerate(STREAMS)},
        positive={name: positive.mean(0)[i].tolist() for i, name in enumerate(STREAMS)},
        translation={
            name: translation.mean(0)[i].tolist() for i, name in enumerate(STREAMS)
        },
    )


def controls(cases):
    out = {}
    for group in sorted({r["group"] for r in cases} | {"unique"}):
        rows = (
            list({r["key"]: r for r in cases}.values())
            if group == "unique"
            else [r for r in cases if r["group"] == group]
        )
        out[group] = {}
        for name in STREAMS:
            pos = np.array([r["positive"][name] for r in rows])
            true = pos.diagonal(axis1=1, axis2=2)
            false = pos[:, [0, 1], [1, 0]]
            ok = true > false
            result = dict(
                correct=int(ok.sum()),
                trials=2 * len(rows),
                both=int(ok.all(-1).sum()),
                true_mean=float(true.mean()),
                other_mean=float(false.mean()),
                positive_correct=int((ok & (true > 0)).sum()),
            )
            for i, suffix in enumerate(("", "_calibrated")):
                rot = np.array([r["scores"][name + suffix] for r in rows])
                tx = np.array([r["translation"][name][i] for r in rows])
                best = rot.max(-1)
                result["drag" + suffix] = dict(
                    rotation_mean=float(best.mean()),
                    positive=int((best > 0).sum()),
                    translation_mean=float(tx.mean()),
                    beats_translation=int((best > tx).sum()),
                )
            out[group][name] = result
    return out


def latent_control(views, job, keep):
    """Recover the imposed axis from DCAE-V alone, before the first block."""
    z = views[0].reshape(8, 8, 32)
    t = -np.stack([np.gradient(z, axis=i).reshape(64, 32) for i in (1, 0)], -1)
    p, _, _, _ = geometry(job)
    nominal = np.einsum("qci,rqi->rqc", t, perp(GRID[None] - p[:, None]))
    observed = views[[5, 7]] - views[[6, 8]]

    def unit(a):
        a = a[:, keep].reshape(2, -1)
        return a / np.linalg.norm(a, axis=1, keepdims=True)

    return unit(observed) @ unit(nominal).T


def run(root):
    jobs = {k: (j, d) for k, j, d in inputs(root)}
    rows = json.loads((root / "labels.json").read_text())
    audit([r | jobs[r["key"]][0] for r in rows], jobs)
    if {f.stem for f in (root / "maps").glob("*.npz")} != jobs.keys():
        raise ValueError("Expected complete coverage")
    cache = {}
    baseline = []
    for key, (job, (v, _, _)) in jobs.items():
        with np.load(root / "maps" / (key + ".npz")) as a:
            views, keep, steps = interventions(v[0], job)
            baseline.append(latent_control(views, job, keep))
            if (
                a["key"].item() != key
                or not np.array_equal(a["keep"], keep)
                or not np.array_equal(a["steps"], steps)
            ):
                raise ValueError("Probe geometry or source changed")
            cache[key] = readout(a["gram"], job, a["keep"], a["steps"])
    cases = []
    for row in rows:
        key = row["key"]
        job = jobs[key][0]
        cases.append(
            dict(
                **row,
                **cache[key],
                image=job["image"],
                points=job["points"],
                grab=job["grab"],
            )
        )
    results = {r["id"]: r["scores"] for r in cases}
    report = higher_wins(rows, results)
    check = controls(cases)
    latent = np.stack(baseline)
    true = latent.diagonal(axis1=1, axis2=2)
    other = latent[:, [0, 1], [1, 0]]
    check["input_only"] = dict(
        correct=int((true > other).sum()),
        trials=true.size,
        true_mean=float(true.mean()),
        other_mean=float(other.mean()),
    )
    for name, data in (
        ("summary", report),
        ("verdicts", results),
        ("controls", check),
        ("gallery", dict(cases=cases)),
    ):
        (root / (name + ".json")).write_text(
            json.dumps(data, allow_nan=False, indent=2 if name != "gallery" else None)
            + "\n"
        )
    print("Complete pairs / individual wins. Unpaired clips show wins only.")
    for name, methods in report.items():
        print(
            name,
            " ".join(
                f"{k}={r.get('both', '-')}/{r['wins']}" for k, r in methods.items()
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
