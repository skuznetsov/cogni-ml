"""Cross-layout readouts of hidden attention and FFN outputs under an opaque panel."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from scene_pivot_trace import LAYERS, WIDTH, activations, digest, read, save
from scene_print_occluded import (
    FULL,
    HEADS,
    HIDDEN,
    cover,
    PANEL,
    PROTOCOL,
    SEEDS,
    samples,
    sites,
    source_fields,
    windows,
)
from scene_print_trio_score import assign, fabric, metrics, paths

METHODS = dict(
    attn="Attention under panel",
    ffn="FFN under panel",
    joint="Mean attention/FFN similarity",
    residual="Residual after attention",
    input="Noisy VAE at edges",
    wall="Attention on wall",
    edge="Attention outside panel",
    visible="Visible VAE paths",
)
# Slot 0 is the token input. Each following block stores four pre/post-residual taps.
TAPS = dict(attn=(1, 0), ffn=(3, 0), residual=(2, 0), wall=(1, 2), edge=(1, 1))
SUBTRACTION = dict(
    shift_attn="Attention under panel · score difference",
    shift_ffn="FFN under panel · score difference",
    shift_edge="Edge attention · score difference",
)
RIDGE = 0.1


def records(info):
    for group, keys in info["groups"].items():
        first = info["cases"][keys[0]]
        if any(
            info["cases"][k]["group"] != group
            or any(first[f] != info["cases"][k][f] for f in ("layout", "tops", "skirts"))
            for k in keys
        ):
            raise ValueError("Shared control has incompatible anchors")
    if info["groups"].keys() & info["cases"].keys():
        raise ValueError("Group identifiers collide with scene names")
    return list(info["cases"]) + list(info["groups"])


def anchors(info, key):
    return info["cases"][info["groups"].get(key, [key])[0]]


def patches(case):
    w = windows(case)
    return np.array(
        [
            [w[f"{prefix}{end}{i}"] for end in ("top", "hem") for i in range(3)]
            for prefix in ("", "outside_", "wall_")
        ]
    )


def pooled(trace, rows, ids):
    index = np.searchsorted(rows, ids)
    if not np.array_equal(np.asarray(rows)[index], ids):
        raise ValueError("Missing probe rows")
    return trace[:, index].mean(axis=3)


def verified_trace(work, kind, key, info, entry, stamp, x):
    rows = sites(info, key)
    if entry["rows"] != rows or entry.get("qk_only") or "patch" in entry:
        raise ValueError("Wrong tap")
    for role, extension in (("input", "sample"), ("output", "clean"), ("trace", "trace")):
        expected = work / (key + "." + extension)
        if Path(entry[role]) != expected or digest(expected) != stamp[role]:
            raise ValueError("Changed trace data")
    if Path(entry["input"]).read_bytes() != x.astype("<f4").tobytes():
        raise ValueError("Unexpected noisy input")
    return activations(work / (key + ".trace"), kind, rows), rows


def extract(root, kind, seed):
    info = read(root / "design.json")
    if info["protocol"] != PROTOCOL:
        raise ValueError("Unexpected protocol")
    data = samples(source_fields(root, kind, info), seed)
    work = root / kind / str(seed)
    jobs = {j["id"]: j for j in read(work / "jobs.json")}
    hashes = read(work / "hashes.json")
    keys = records(info)
    if hashes[keys[0]]["output"] != hashes["replay"]["output"]:
        raise ValueError("Replay mismatch")

    def load(key):
        return verified_trace(work, kind, key, info, jobs[key], hashes[key], data[key])

    blank, rows = load("blank")
    refs = {}
    features = {
        name: np.lib.format.open_memmap(
            work / (name + ".npy"),
            mode="w+",
            dtype="<f4",
            shape=(LAYERS[kind], len(keys), 6, WIDTH[kind]),
        )
        for name in TAPS
    }
    inputs = []
    for n, key in enumerate(keys):
        case = anchors(info, key)
        ids = patches(case)
        if not HIDDEN[ids[0]].all() or HIDDEN[ids[1:]].any():
            raise ValueError("Bad hidden/exterior split")
        if case["layout"] not in refs:
            refs[case["layout"]] = pooled(blank, rows, ids)
        t, tr = load(key)
        if not np.array_equal(
            t[0, np.searchsorted(tr, ids[0])], blank[0, np.searchsorted(rows, ids[0])]
        ):
            raise ValueError("Input projection leaked hidden information")
        delta = pooled(t, tr, ids) - refs[case["layout"]]
        if not np.isfinite(delta).all():
            raise ValueError("Non-finite values")
        for name, (slot, patch) in TAPS.items():
            features[name][:, n] = delta[slot::4, patch]
        inputs.append(data[key][ids[1]].mean(1))
    for a in features.values():
        a.flush()
    np.save(work / "input.npy", np.asarray(inputs)[None])
    save(
        work / "extraction.json",
        dict(
            design=digest(root / "design.json"),
            keys=keys,
            native=digest(work / "hashes.json"),
            files={k: digest(work / (k + ".npy")) for k in (*TAPS, "input")},
        ),
    )
    print(kind, seed, "checked all trace hashes, hidden projections and replay", flush=True)


def gram(features):
    """Mean per-layer cosine over the six separate anchors of every scene."""
    n = features[0].shape[1] * 6 * len(features)
    total = np.zeros((n, n), dtype=np.float64)
    for layer in range(len(features[0])):
        x = np.concatenate([f[layer] for f in features]).reshape(n, -1)
        x /= np.maximum(1e-12, np.linalg.norm(x, axis=-1, keepdims=True))
        total += x @ x.T
    return total / len(features[0])


def kernels(root, kind, info):
    stores = [root / kind / str(s) for s in SEEDS]
    manifests = [read(work / "extraction.json") for work in stores]
    for work, m in zip(stores, manifests):
        if (
            m["keys"] != records(info)
            or m["design"] != digest(root / "design.json")
            or m["native"] != digest(work / "hashes.json")
        ):
            raise ValueError("Mismatched feature manifest")
    out = {}
    for method in (*TAPS, "input"):
        arrays = []
        for work, m in zip(stores, manifests):
            path = work / (method + ".npy")
            if digest(path) != m["files"][method]:
                raise ValueError("Changed pooled features")
            arrays.append(np.load(path, mmap_mode="r"))
        out[method] = gram(arrays)
    out["joint"] = (out["attn"] + out["ffn"]) / 2
    return out


def edge_kernel(sim):
    """Quadratic kernel on ordered pairs of top and hem vectors, with no slot IDs."""
    n = len(sim) // 6
    if sim.shape != (6 * n, 6 * n) or not np.isfinite(sim).all():
        raise ValueError("Expected finite six-anchor similarities")
    top = np.repeat(np.arange(n * 6).reshape(-1, 6)[:, :3], 3, axis=1).ravel()
    hem = np.tile(np.arange(n * 6).reshape(-1, 6)[:, 3:], (1, 3)).ravel()
    dot = (sim[np.ix_(top, top)] + sim[np.ix_(hem, hem)]) / 2
    return (1 + dot) ** 2 / 4


def predict(kernel, train, test, truth):
    """Balanced ridge with a free intercept. Only training labels enter the solve."""
    y = np.where(np.asarray(truth)[:, :, None] == np.arange(3), 1.0, -1.0).ravel()
    a = (9 * np.asarray(train)[:, None] + np.arange(9)).ravel()
    b = (9 * np.asarray(test)[:, None] + np.arange(9)).ravel()
    return solve(kernel, a, b, y).reshape(-1, 3, 3)


def solve(kernel, a, b, y):
    if len(a) != len(y) or not np.any(y > 0) or not np.any(y < 0) or np.intersect1d(a, b).size:
        raise ValueError("Invalid train/test partition")
    counts = np.where(y > 0, (y > 0).sum(), (y < 0).sum())
    system = np.ones((len(y) + 1, len(y) + 1))
    system[:-1, :-1] = kernel[np.ix_(a, a)] + np.diag(RIDGE * 2 * counts / len(y))
    system[-1, -1] = 0.0
    coef = np.linalg.solve(system, np.r_[y, 0.0])
    return kernel[np.ix_(b, a)] @ coef[:-1] + coef[-1]


def folds(info):
    names = records(info)
    entries = [(s, k) for s in SEEDS for k in names]
    for seed in SEEDS:
        for layout in sorted({c["layout"] for c in info["cases"].values()}):
            train = [
                i
                for i, (s, k) in enumerate(entries)
                if s != seed and k in info["cases"] and info["cases"][k]["layout"] != layout
            ]
            test = [
                i
                for i, (s, k) in enumerate(entries)
                if s == seed and anchors(info, k)["layout"] == layout
            ]
            yield train, test, [info["cases"][entries[i][1]]["truth"] for i in train]


def readout(sim, info):
    matrix = edge_kernel(sim)
    out = np.full((len(matrix) // 9, 3, 3), np.nan)
    for train, test, y in folds(info):
        out[test] = predict(matrix, train, test, y)
    if not np.isfinite(out).all():
        raise ValueError("Incomplete held-out predictions")
    return out.reshape(len(SEEDS), len(records(info)), 3, 3)


def loose_probe(sim, info):
    """Classify each top independently, with no skirt inputs or required null count."""
    kernel = (1 + sim) ** 2 / 4
    out = np.full((len(sim) // 6, 3), np.nan)
    for train, test, truth in folds(info):
        a = (np.asarray(train)[:, None] * 6 + np.arange(3)).ravel()
        b = (np.asarray(test)[:, None] * 6 + np.arange(3)).ravel()
        labels = np.where(np.asarray(truth) == -1, 1.0, -1.0).ravel()
        out[test] = solve(kernel, a, b, labels).reshape(-1, 3)
    if not np.isfinite(out).all():
        raise ValueError("Incomplete top-only probe")
    return out.reshape(len(SEEDS), len(records(info)), 3)


def loose_counts(logits, info):
    preds = logits[:, : len(info["cases"])] > 0
    labels = np.asarray([c["truth"] for c in info["cases"].values()]) < 0
    partial = labels.any(axis=1)
    return dict(
        missing_owner=int((preds[:, partial] == labels[partial]).all(axis=-1).sum()),
        full_false_missing=int(preds[:, ~partial].any(axis=-1).sum()),
    )


def partners(info):
    keys = records(info)
    return np.array([keys.index(anchors(info, k)["group"]) for k in keys])


def contrast_gram(sim, info):
    """Suppress the matched fully covered scene in normalized feature space."""
    keys = records(info)
    partner = partners(info)
    row = (np.arange(len(SEEDS))[:, None] * len(keys) + partner).ravel()
    idx = (6 * row[:, None] + np.arange(6)).ravel()
    delta = (sim - sim[:, idx]) - (sim[idx, :] - sim[np.ix_(idx, idx)])
    norm = np.sqrt(np.maximum(1e-12, np.diag(delta)))
    return delta / norm[:, None] / norm[None, :]


def diagnostics(root, kind, info, kernels_by_method, scores):
    # Exploratory. Both panels come from the same visible image and share the noise.
    for c in info["cases"].values():
        with Image.open(root / c["frame"]) as x, Image.open(root / c["opaque"]) as y:
            if not np.array_equal(cover(np.asarray(x), FULL), np.asarray(y)):
                raise ValueError("Cannot obtain wider cover from the observed scene")
    rows = partners(info)
    top = {k: loose_probe(v, info) for k, v in kernels_by_method.items()}
    shift = {k: scores[k] - scores[k][:, rows] for k in kernels_by_method}
    contrast = {k: readout(contrast_gram(v, info), info) for k, v in kernels_by_method.items()}
    np.savez(
        root / kind / "diagnostics.npz",
        **{
            f"{name}_{k}": v
            for name, arrays in (("top", top), ("shift", shift), ("contrast", contrast))
            for k, v in arrays.items()
        },
    )
    return dict(
        top_only={k: loose_counts(v, info) for k, v in top.items()},
        score_difference=evaluate(info, shift)["counts"],
        feature_difference=evaluate(info, contrast)["counts"],
    )


def visibility(z, case, bounds):
    """Give every candidate path perfect (equal) support inside the panel."""
    support = fabric(z, case["tops"])
    a, b = bounds
    support[a * len(support) // 512 : b * len(support) // 512] = 1
    return paths(support, case["tops"], case["skirts"])


def slope_control(rgb, case):
    """Positive control only. Invert the known fixture curve from the 16 visible rows."""
    red = rgb[:, :, 0].astype(float) - rgb[:, :, 1] > 60
    y = np.arange(PANEL[1], FULL[1])
    t = (y - FULL[0]) / (FULL[1] - FULL[0])
    w = 1 - t * t * (3 - 2 * t)
    x = np.arange(512)
    out = np.full((3, 3), -1.0)
    for j, (end, _) in enumerate(case["skirts"]):
        mask = red[y] & (np.abs(x - end) < 56)
        if not mask.any(axis=1).all():
            continue
        centers = (mask.argmax(1) + 511 - mask[:, ::-1].argmax(1)) / 2
        for i, (start, _) in enumerate(case["tops"]):
            errors = centers - (start - end) * w
            out[i, j] = 1 - np.abs(errors - errors.mean()).mean() / 4
    return out


def swap_check(cases, matrices):
    """Diagnostic only. Match two scenes where only the two skirt owners switch."""
    paired = {}
    for key, c in cases.items():
        t = c["truth"]
        if -1 in t:
            paired.setdefault((c["layout"], t.index(-1)), []).append(key)
    wins = both = ties = 0
    for a, b in paired.values():

        def value(scene, reference):
            return sum(
                matrices[scene][i, j] for i, j in enumerate(cases[reference]["truth"]) if j >= 0
            )

        left = value(a, a) - value(a, b)
        right = value(b, b) - value(b, a)
        wins += int(left + right > 1e-10)
        ties += int(abs(left + right) <= 1e-10)
        both += int(min(left, right) > 1e-10)
    return dict(pairs=len(paired), positive=wins, both=both, ties=ties)


def evaluate(info, scores):
    keys = records(info)
    cases = info["cases"]
    preds = {}
    blind = {}
    for i, seed in enumerate(SEEDS):
        pred = {
            key: {m: assign(a[i, j])[0] for m, a in scores.items()} for j, key in enumerate(keys)
        }
        preds[str(seed)] = {k: pred[k] for k in cases}
        blind[str(seed)] = {k: pred[c["group"]] for k, c in cases.items()}
    counts = {}
    for m in scores:
        seeds = SEEDS[:1] if m in ("visible", "slope") else SEEDS

        def trials(values, chosen):
            return [(k, values[str(s)][k][m]) for s in chosen for k in cases]

        swaps = [swap_check(cases, dict(zip(keys, scores[m][i]))) for i in range(len(seeds))]
        counts[m] = dict(
            total=metrics(cases, trials(preds, seeds)),
            opaque=metrics(cases, trials(blind, seeds)),
            by_seed={str(s): metrics(cases, trials(preds, [s])) for s in seeds},
            swaps={k: sum(w[k] for w in swaps) for k in swaps[0]},
        )
    return dict(
        methods={**METHODS, **SUBTRACTION, "slope": "Known curve (RGB control)"},
        deterministic=["visible", "slope"],
        predictions=preds,
        opaque_predictions=blind,
        counts=counts,
    )


def report_model(root, kind, info):
    if info["protocol"] != PROTOCOL or list(METHODS) != PROTOCOL["branches"]:
        raise ValueError("Unexpected protocol")
    cache = root / kind / "grams.npz"
    cert = cache.with_suffix(".json")
    source = [digest(root / kind / str(s) / "extraction.json") for s in SEEDS] + [
        digest(root / "design.json")
    ]
    if cert.exists():
        if read(cert) != dict(inputs=source, output=digest(cache)):
            raise ValueError("Stale similarity matrices")
        with np.load(cache) as data:
            kernels_by_method = dict(data)
    else:
        kernels_by_method = kernels(root, kind, info)
        np.savez(cache, **kernels_by_method)
        save(cert, dict(inputs=source, output=digest(cache)))
    scores = {k: readout(v, info) for k, v in kernels_by_method.items()}
    fields = source_fields(root, kind, info)
    visible = [
        visibility(fields[k], anchors(info, k), PANEL if k in info["cases"] else PROTOCOL["opaque"])
        for k in records(info)
    ]
    scores["visible"] = np.repeat(np.asarray(visible)[None], len(SEEDS), axis=0)
    # This extra positive control knows the renderer, unlike the frozen probes.
    slope = []
    for key in records(info):
        with Image.open(root / "frames" / (key + ".png")) as image:
            slope.append(slope_control(np.asarray(image), anchors(info, key)))
    scores["slope"] = np.repeat(np.asarray(slope)[None], len(SEEDS), axis=0)
    # Show selected exploratory comparisons next to the original single-pass results.
    for method in SUBTRACTION:
        raw = scores[method.removeprefix("shift_")]
        scores[method] = raw - raw[:, partners(info)]
    np.savez(root / kind / "scores.npz", **scores)
    model = evaluate(info, scores)
    model["diagnostics"] = diagnostics(root, kind, info, kernels_by_method, scores)
    for m, c in model["counts"].items():
        a = c["total"]
        print(
            kind,
            m,
            *(
                a[k]
                for k in (
                    "partial_exact",
                    "missing_owner",
                    "full_exact",
                    "full_false_missing",
                    "correct_links",
                )
            ),
            c["swaps"],
            flush=True,
        )
    save(root / kind / "report.json", model)
    return model


def report(root, kinds):
    info = read(root / "design.json")
    models = {kind: report_model(root, kind, info) for kind in kinds}
    if set(kinds) == set(HEADS):
        save(
            root / "results.json",
            dict(seeds=list(SEEDS), cases=info["cases"], models=models, protocol=PROTOCOL),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("extract", "report"))
    cli.add_argument("root", type=Path)
    cli.add_argument("--kind", choices=tuple(HEADS))
    cli.add_argument("--seed", type=int, choices=SEEDS)
    args = cli.parse_args()
    root = args.root.resolve()
    if args.stage == "extract" and args.kind and args.seed:
        extract(root, args.kind, args.seed)
    elif args.stage == "report":
        report(root, [args.kind] if args.kind else list(HEADS))
    else:
        cli.error("Missing model or seed")
