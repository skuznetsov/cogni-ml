"""Read native Q/K traces and test dress ownership with and without a slot list."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.special import logsumexp

from scene_fabric_probe import field
from scene_pivot_trace import LAYERS, WIDTH, digest, read, save
from scene_print_packed import _grid
from scene_print_trio import HEADS, PROTOCOL, SEEDS, SIGMA, inputs, sample, sites


def mass(query, key):
    logits = np.einsum("lqhd,lkhd->lhqk", query, key, dtype=np.float64)
    return logsumexp(logits / np.sqrt(query.shape[-1]), axis=-1).mean(-1)


def matrices(taps, selected):
    """Log masses before row centering. The common softmax denominator cancels."""
    names = ["bar"] + [f"{part}{i}" for part in ("top", "upper", "wall") for i in range(3)]
    scores = {
        name: np.stack([mass(taps[name][:, 0], taps[f"hem{j}"][:, 1]) for j in range(3)])
        for name in names
    }
    chosen = []
    for i in range(3):
        vectors = []
        for item in selected:
            name = item["query"]
            value = scores[("upper" if name.startswith("upper") else "top") + str(i)]
            if name.endswith("_minus_bar"):
                value = value - scores["bar"]
            vectors.append(value[:, item["layer"], item["head"]])
        chosen.append(np.mean(vectors, axis=0))

    def avg(prefix):
        return np.stack([scores[f"{prefix}{i}"].mean((1, 2)) for i in range(3)])

    all_heads, wall = avg("top"), avg("wall")
    return dict(
        first_top8=np.stack(chosen), all_heads=all_heads, wall=wall, minus_wall=all_heads - wall
    )


def extract(root, kind, seed):
    info = read(root / "design.json")
    if info["protocol"] != PROTOCOL or seed not in SEEDS:
        raise ValueError("Unexpected protocol")
    work = root / kind / str(seed)
    hashes = read(work / "hashes.json")
    source = inputs(root, kind, info)
    first = next(iter(source))
    if digest(work / "replay.clean") != hashes[first]["output"]:
        raise ValueError("Bad replay")
    result = {}
    for key, case in info["cases"].items():
        trace = work / (key + ".trace")
        x = work / (key + ".sample")
        if (
            digest(trace) != hashes[key]["trace"]
            or digest(x) != hashes[key]["input"]
            or digest(work / (key + ".clean")) != hashes[key]["output"]
            or x.read_bytes() != sample(source[key], case, seed).tobytes()
        ):
            raise ValueError(f"Unexpected trace or input for {key}")
        ids = sites(case)
        rows = sorted(sum(ids.values(), []))
        block = np.fromfile(trace, "<f4").reshape(
            LAYERS[kind], 2, len(rows), HEADS[kind], WIDTH[kind] // HEADS[kind]
        )
        if not np.isfinite(block).all():
            raise ValueError("Nonfinite trace")
        taps = {name: np.take(block, np.searchsorted(rows, r), axis=2) for name, r in ids.items()}
        result[key] = {name: a.tolist() for name, a in matrices(taps, info["sites"][kind]).items()}
    save(
        work / "scores.json",
        dict(
            design=digest(root / "design.json"),
            native=digest(work / "hashes.json"),
            kind=kind,
            seed=seed,
            matrices=result,
        ),
    )
    print(kind, seed, len(result), "checked traces", flush=True)


MATCHES = [
    p
    for p in product(range(-1, 3), repeat=3)
    if len({j for j in p if j >= 0}) == sum(j >= 0 for j in p)
]


def assign(scores, slots=None):
    """Use a null of zero. Only center when the occupied columns are supplied."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != (3, 3) or not np.isfinite(scores).all():
        raise ValueError("Expected a finite 3x3 matrix")
    candidates = MATCHES
    if slots is not None:
        slots = sorted(set(slots))
        candidates = [p for p in MATCHES if sorted(j for j in p if j >= 0) == slots]
        if slots:
            scores = scores - scores[:, slots].mean(axis=1, keepdims=True)
    totals = [sum(scores[i, j] for i, j in enumerate(p) if j >= 0) for p in candidates]
    best = max(totals)
    winners = [p for p, s in zip(candidates, totals) if np.isclose(s, best, rtol=0, atol=1e-12)]
    return list(min(winners, key=lambda p: sum(j >= 0 for j in p))), len(winners)


def fabric(z, tops):
    """Estimate a fabric direction from the three clicked tops and frame border only."""
    grid = _grid(z).astype(np.float64)
    n = len(grid)
    y, x = (np.indices((n, n)) + 0.5) * 512 / n
    ids = np.logical_or.reduce([(abs(x - a) < 16) & (abs(y - b) < 16) for a, b in tops])
    wall = grid[(y < 32) | (x < 24) | (x > 488)].mean(0)
    direction = grid[ids].mean(0) - wall
    return np.clip((grid - wall) @ direction / max(direction @ direction, 1e-12), 0, 1)


def paths(evidence, tops, skirts):
    """Best continuity along a small bank of diagonal and near-vertical paths."""
    t = np.linspace(0, 1, 41)
    curves = np.array(
        [
            np.tanh((t - center) / width)
            for center in (0.4, 0.5, 0.6)
            for width in (0.16, 0.24, 0.34)
        ]
    )
    curves = (curves - curves[:, :1]) / (curves[:, -1:] - curves[:, :1])
    scores = np.zeros((3, 3))
    for i, (a, b) in enumerate(tops):
        for j, (c, d) in enumerate(skirts):
            x = a + (c - a) * curves
            y = np.broadcast_to(b + (d - b) * t, x.shape)
            support = map_coordinates(
                evidence, np.stack([y, x]) * len(evidence) / 512 - 0.5, order=1
            )
            strength = np.exp(np.log(np.maximum(0.03, support)).mean(1))
            scores[i, j] = min(strength.max(), support[0, -1]) - 0.5
    return scores


def flexible(evidence, tops, skirts):
    """Track material and slope through crossings, without a curve template."""
    # One transition per eight vertical pixels. Penalize changes of direction.
    rows = {y for _, y in tops}
    ends = {y for _, y in skirts}
    if (
        len(rows) != 1
        or len(ends) != 1
        or min(ends) <= min(rows)
        or any(x % 8 or y % 8 or not 0 < x < 512 for x, y in [*tops, *skirts])
    ):
        raise ValueError("Expected aligned anchor rows on the 8 px grid")
    y, x = np.mgrid[min(rows) : min(ends) + 1 : 8, 0:512:8]
    support = map_coordinates(evidence, np.stack([y, x]) * len(evidence) / 512 - 0.5, order=1)
    logp = np.log(np.maximum(support, 0.03))
    velocity = np.arange(-4, 5)
    origin = np.arange(64) - velocity[:, None]
    valid = (origin >= 0) & (origin < 64)
    cost = 0.06 * (velocity[:, None] - velocity[None, :]) ** 2 + 0.02 * velocity[:, None] ** 2
    destination = np.array([x // 8 for x, _ in skirts])
    scores = []
    for start, _ in tops:
        state = np.full((9, 64), -np.inf)
        state[4, start // 8] = logp[0, start // 8]
        for row in logp[1:]:
            best = (state[None, :, :] - cost[:, :, None]).max(axis=1)
            moved = np.take_along_axis(best, np.clip(origin, 0, 63), axis=1)
            state = np.where(valid, moved + row, -np.inf)
        confidence = np.exp(state[:, destination].max(axis=0) / len(logp))
        scores.append(np.minimum(confidence, support[-1, destination]) - 0.5)
    return np.stack(scores)


def latent(z, tops, skirts, seed=None, tracker=paths):
    # No matched exterior, candidate equalization, occupancy or other scenes here.
    if seed is not None:
        noise = np.random.default_rng(seed).standard_normal(z.shape, dtype=np.float32)
        z = (1 - SIGMA) * z + SIGMA * noise
    return tracker(fabric(z, tops), tops, skirts)


def metrics(cases, predictions):
    result = dict(
        partial=0,
        partial_exact=0,
        missing_owner=0,
        full=0,
        full_exact=0,
        full_false_missing=0,
        correct_links=0,
        links=0,
        missing_tp=0,
        missing_fp=0,
        missing_fn=0,
        right_count=0,
        correct_slots=0,
    )
    for key, pred in predictions:
        target = cases[key]["truth"]
        status = "partial" if -1 in target else "full"
        result[status] += 1
        result[status + "_exact"] += pred == target
        result["right_count"] += pred.count(-1) == target.count(-1)
        result["correct_slots"] += sorted(pred) == sorted(target)
        if status == "partial":
            result["missing_owner"] += [x < 0 for x in pred] == [x < 0 for x in target]
        else:
            result["full_false_missing"] += -1 in pred
        for p, t in zip(pred, target):
            result["links"] += t >= 0
            result["correct_links"] += t >= 0 and t == p
            result["missing_tp"] += p == t == -1
            result["missing_fp"] += p == -1 and t >= 0
            result["missing_fn"] += p >= 0 and t == -1
    return result


def load_matrices(root, kind, seed, info):
    work = root / kind / str(seed)
    item = read(work / "scores.json")
    if (
        item["design"] != digest(root / "design.json")
        or item["native"] != digest(work / "hashes.json")
        or item["kind"] != kind
        or item["seed"] != seed
        or set(item["matrices"]) != set(info["cases"])
    ):
        raise ValueError("Mismatched score package")
    return {k: {name: np.asarray(a) for name, a in v.items()} for k, v in item["matrices"].items()}


def evaluate(root, kind, info):
    cases = info["cases"]
    primary = PROTOCOL["primary"][kind]
    methods = dict(
        frozen="Q/K · " + ("eight selected" if kind == "qwen" else "all minus wall"),
        all_heads="Q/K · all heads",
        wall="Q/K · wall only",
        matched="Q/K · subtract matched mean",
        matched_wall="Q/K · wall minus matched mean",
        distance="Geometry · centered distance",
        same_input="VAE · matched input",
        continuity="VAE · noisy paths",
        flexible="VAE · noisy slope tracker",
        clean="VAE · clean paths",
    )
    predictions = {}
    ties = {}
    details = {}
    folder = root / kind / "encode"
    hashes = read(folder / "hashes.json")
    raw = {}
    for key, c in cases.items():
        path = folder / (key + ".f32")
        if digest(path) != hashes[key] or digest(root / c["frame"]) != info["images"][key]:
            raise ValueError("Invalid raw latent or frame")
        raw[key] = field(path)
    controlled = inputs(root, kind, info)
    for s in SEEDS:
        matrices_by_case = load_matrices(root, kind, s, info)
        seed = str(s)
        predictions[seed] = {}
        details[seed] = {}
        ties[seed] = {}
        for key, c in cases.items():
            # Forced diagnostics alone have the list of occupied slots.
            slots = sorted(j for j in c["truth"] if j >= 0)
            same = [
                k
                for k, v in cases.items()
                if v["layout"] == c["layout"] and sorted(j for j in v["truth"] if j >= 0) == slots
            ]
            a = matrices_by_case[key]
            reference = np.mean([matrices_by_case[k][primary] for k in same], axis=0)
            distance = -np.linalg.norm(
                np.asarray(c["tops"])[:, None] - np.asarray(c["skirts"]), axis=2
            )
            forced = dict(
                frozen=a[primary],
                all_heads=a["all_heads"],
                wall=a["wall"],
                matched=a[primary] - reference,
                matched_wall=a["wall"]
                - np.mean([matrices_by_case[k]["wall"] for k in same], axis=0),
                distance=distance,
            )
            # Consume exactly the same latent array as the DiT, with no second noise draw.
            controlled_scores = latent(sample(controlled[key], c, s), c["tops"], c["skirts"])
            blind = dict(
                continuity=latent(raw[key], c["tops"], c["skirts"], s),
                flexible=latent(raw[key], c["tops"], c["skirts"], s, flexible),
                clean=latent(raw[key], c["tops"], c["skirts"]),
            )
            results = {name: assign(b, slots) for name, b in forced.items()}
            results["same_input"] = assign(controlled_scores)
            results.update({name: assign(b) for name, b in blind.items()})
            predictions[seed][key] = {m: r[0] for m, r in results.items()}
            ties[seed][key] = {m: r[1] for m, r in results.items() if r[1] > 1}
            details[seed][key] = {
                m: b.tolist() for m, b in dict(blind, same_input=controlled_scores).items()
            }
    counts = {}
    for method in methods:
        used = SEEDS[:1] if method in ("clean", "distance") else SEEDS
        rows = [(s, k, predictions[str(s)][k][method]) for s in used for k in cases]
        counts[method] = dict(
            total=metrics(cases, [(k, p) for _, k, p in rows]),
            by_seed={str(s): metrics(cases, [(k, p) for t, k, p in rows if t == s]) for s in used},
            by_layout={
                a: metrics(cases, [(k, p) for _, k, p in rows if cases[k]["layout"] == a])
                for a in ("A", "B")
            },
            ties=sum(method in ties[str(s)][k] for s, k, _ in rows),
        )
    save(root / kind / "latent-scores.json", details)
    return dict(
        methods=methods,
        predictions=predictions,
        counts=counts,
        deterministic=["clean", "distance"],
        forced=list(forced),
    )


def report(root):
    info = read(root / "design.json")
    if info["protocol"] != PROTOCOL:
        raise ValueError("Unexpected protocol")
    models = {k: evaluate(root, k, info) for k in HEADS}
    save(root / "results.json", dict(seeds=list(SEEDS), cases=info["cases"], models=models))
    for kind, model in models.items():
        for name, c in model["counts"].items():
            print(kind, name, c["total"], "ties", c["ties"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("extract", "report"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--kind", choices=tuple(HEADS))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    if args.stage == "report":
        report(args.root)
    elif args.kind and args.seed:
        extract(args.root, args.kind, args.seed)
    else:
        parser.error("extract requires --kind and --seed")
