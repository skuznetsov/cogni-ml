"""Secondary, training-only criterion independent of the frozen head's scale."""

import argparse
from pathlib import Path

import numpy as np
from scene_fabric_probe import (
    FACTORS,
    PALETTE,
    TRAIN,
    activations,
    key,
    patch,
    read,
    save,
    score,
    site,
)


def normalized_pairs(layout):
    a, b, c, d = layout
    pairs = np.array([[c - a, d - b], [b - a, d - c]], dtype=float)
    norms = np.linalg.norm(pairs, axis=-1, keepdims=True)
    if np.any(norms <= 0) or not np.isfinite(norms).all():
        raise ValueError("Missing or nonfinite training contrast")
    return pairs / norms


def stability(first, second):
    """Minimum within-attribute cosine minus worst cross-attribute similarity."""
    a, b = normalized_pairs(first), normalized_pairs(second)
    # factor x nuisance level x site x hidden
    matched = np.einsum("fisw,fjsw->fijs", a, b)
    cross = np.einsum("fisw,fjsw->fijs", a, b[::-1])
    return matched.min((1, 2)) - abs(cross).max((1, 2))


def select(root, kind, noninitial=False):
    source = root / kind / "trace"
    out = root / ("noninitial" if noninitial else "stability")
    out.mkdir(exist_ok=True)
    if not (out / "stimuli.json").exists():
        (out / "stimuli.json").symlink_to(root / "stimuli.json")
    target = out / kind
    target.mkdir()
    (target / "trace").symlink_to(source)
    rows = read(root / "stimuli.json")["rows"]

    if noninitial:
        increments = read(root / kind / "selection.json")["increments"]
        sites = {}
        for factor, values in zip(FACTORS, increments):
            idx = 2 + int(np.argmax(values[2:]))
            if not values[idx] > 0:
                raise ValueError("No positive site after the first block")
            sites[factor] = dict(index=idx, **site(idx), gain=values[idx])
        save(target / "selection.json", dict(sites=sites, train=list(TRAIN), excluded=[0]))
        print(kind, sites, flush=True)
        return

    def pool(layout, bits):
        a = activations(source / (key(layout, *bits) + ".trace"), kind, rows)
        return a[1::2].mean(axis=1, dtype=np.float64)

    scores = stability(*[[pool(layout, bits) for bits in PALETTE] for layout in TRAIN])
    sites = {}
    for factor, values in zip(FACTORS, scores):
        idx = int(np.argmax(values))
        sites[factor] = dict(index=idx, **site(idx), stability=float(values[idx]))
    save(target / "selection.json", dict(sites=sites, scores=scores.tolist(), train=list(TRAIN)))
    print(kind, sites, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("select", "patch", "score"))
    cli.add_argument("root", type=Path)
    cli.add_argument("kind", choices=("qwen", "ideo"))
    cli.add_argument("--base", type=Path)
    cli.add_argument(
        "--noninitial",
        action="store_true",
        help="Use the exploratory frozen-head ranking without block zero",
    )
    args = cli.parse_args()
    variant = "noninitial" if args.noninitial else "stability"
    root, k = args.root.resolve(), args.kind
    if args.stage == "select":
        select(root, k, args.noninitial)
    elif args.stage == "patch":
        if not args.base:
            cli.error("patch requires --base")
        patch(root / variant, k, args.base.resolve(), root / (k + "-probe"))
    else:
        score(root / variant, k)
