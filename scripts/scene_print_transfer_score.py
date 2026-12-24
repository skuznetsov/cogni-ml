"""Evaluate a fixed v65 link readout on matched out-of-family observations."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from scene_pivot_trace import digest, read, save
from scene_print_occluded import HEADS, SEEDS, source_fields, tile
from scene_print_occluded_score import (
    anchors,
    edge_kernel,
    folds,
    gram,
    predict,
    records,
    swap_check,
    slope_control,
)
from scene_print_transfer import check_design, novel
from scene_print_transfer_fixtures import FAMILIES, PROTOCOL
from scene_print_trio_score import MATCHES, assign, metrics

SITES = ("edge", "input")


def verified_grams(root, prior, kind, seed, info, base):
    """One seed of new observations against all three seeds of the original data."""
    old = root / "calibration"
    work = root / kind / str(seed)
    stores = [old / kind / str(s) for s in SEEDS] + [work]
    stamps = [read(p / "extraction.json") for p in stores]
    for i, (folder, stamp) in enumerate(zip(stores, stamps)):
        if folder == work:
            if stamp["keys"] != novel(info) or stamp["calibration"] != digest(
                old / kind / str(seed) / "extraction.json"
            ):
                raise ValueError("Inconsistent transfer manifest")
        elif stamp != read(prior / kind / str(SEEDS[i]) / "extraction.json") or stamp[
            "keys"
        ] != records(base):
            raise ValueError("Calibration failed to reproduce the archived inputs and traces")
        if stamp["native"] != digest(folder / "hashes.json") or stamp["design"] != digest(
            folder.parent.parent / "design.json"
        ):
            raise ValueError("Stale feature manifest")

    source = [digest(p / "extraction.json") for p in stores]
    cache = work / "grams.npz"
    cert = cache.with_suffix(".json")
    if cert.exists():
        if read(cert) != dict(inputs=source, output=digest(cache)):
            raise ValueError("Stale transfer similarities")
        with np.load(cache) as z:
            return dict(z)
    matrices = {}
    for site in SITES:
        arrays = []
        for p, st in zip(stores, stamps):
            path = p / (site + ".npy")
            if digest(path) != st["files"][site]:
                raise ValueError("Changed features")
            arrays.append(np.load(path, mmap_mode="r"))
        matrices[site] = gram([np.concatenate(arrays, axis=1)])
    np.savez(cache, **matrices)
    save(cert, dict(inputs=source, output=digest(cache)))
    return matrices


def frozen_scores(sim, base, info, seed):
    """Use the same v65 fold and solve for all variants of one held-out scene."""
    idx = SEEDS.index(seed)
    names = records(base)
    n = len(names) * len(SEEDS)
    extra = novel(info)
    if sim.shape != (6 * (n + len(extra)),) * 2:
        raise ValueError("Bad transfer Gram matrix dimensions")
    matrix = edge_kernel(sim)
    out = {}
    for train, test, labels in folds(base):
        if test[0] // len(names) != idx:
            continue
        layout = anchors(base, names[test[0] % len(names)])["layout"]
        more = [n + i for i, k in enumerate(extra) if info["cases"][k]["layout"] == layout]
        indices = test + more
        values = predict(matrix, train, indices, labels)
        for i, v in zip(indices, values):
            key = names[i % len(names)] if i < n else extra[i - n]
            out[key] = v
    if set(out) != set(names + extra):
        raise ValueError("Incomplete layout split")
    return out


def paired_scores(raw, info):
    """Remove either the full wide score or just its additive row and column terms."""
    one, wide = [], []
    for key, c in info["cases"].items():
        one.append(raw[c["origin"] if c["family"] == "base" else key])
        wide.append(raw[c["group"]])
    a, b = np.asarray(one), np.asarray(wide)
    additive = b.mean(1, keepdims=True) + b.mean(2, keepdims=True) - b.mean((1, 2), keepdims=True)
    return a, a - b, a - additive


def oracle_pair(matrix, truth, *, count_only=False):
    """Diagnostic only. Supply the count or the exact active rows and columns."""
    candidates = [
        m
        for m in MATCHES
        if m.count(-1) == truth.count(-1) and (count_only or same_active_sets(m, truth))
    ]

    def value(m):
        return sum(matrix[i, j] for i, j in enumerate(m) if j >= 0)

    return bool(all(value(truth) > value(m) + 1e-12 for m in candidates if list(m) != truth))


def same_active_sets(pred, truth):
    return [v < 0 for v in pred] == [v < 0 for v in truth] and sorted(pred) == sorted(truth)


def infer_slots(cases, energy):
    """Fit a scalar foreground threshold on the opposite cut of the original scenes."""
    thresholds = {}
    for layout in sorted({c["layout"] for c in cases.values()}):
        classes = [[], []]
        for k, c in cases.items():
            if c["family"] == "base" and c["layout"] != layout:
                for j, value in enumerate(energy[k]):
                    classes[int(j in c["truth"])].append(value)
        if not all(classes):
            raise ValueError("Expected both occupied and empty training sites")
        thresholds[layout] = float(np.mean([np.median(values) for values in classes]))
    slots = {
        k: [j for j, v in enumerate(energy[k]) if v > thresholds[c["layout"]]]
        for k, c in cases.items()
    }
    return slots, thresholds


def slot_control(root, kind, info):
    """Exploratory cue from the observed VAE at the lower anchors, before noise."""
    data = source_fields(root, kind, info)
    energy = {}
    for k, c in info["cases"].items():
        z = data[k] - data["blank"]
        energy[k] = [float(np.linalg.norm(z[tile(x, y)])) for x, y in c["skirts"]]
    slots, thresholds = infer_slots(info["cases"], energy)
    correct = sum(
        slots[k] == sorted(j for j in c["truth"] if j >= 0) for k, c in info["cases"].items()
    )
    return dict(slots=slots, thresholds=thresholds, correct=correct, energy=energy)


def match_slots(matrix, slots):
    """Only constrain occupied columns. Keep the original scores and free row choice."""
    options = [m for m in MATCHES if sorted(j for j in m if j >= 0) == slots]
    return list(max(options, key=lambda m: sum(matrix[i, j] for i, j in enumerate(m) if j >= 0)))


def comparisons(cases, scores, slots=None):
    """Keep the null decision, conditional identity and free assignment separate."""
    preds = {k: {m: assign(v[k])[0] for m, v in scores.items()} for k in cases}
    counts = {}
    for method, values in scores.items():
        pred = {k: p[method] for k, p in preds.items()}
        row = metrics(cases, pred.items())
        partial = [k for k, c in cases.items() if -1 in c["truth"]]
        row["active_sets"] = sum(same_active_sets(pred[k], cases[k]["truth"]) for k in partial)
        row["oracle_count"] = sum(
            oracle_pair(values[k], cases[k]["truth"], count_only=True) for k in partial
        )
        row["oracle_pair"] = sum(oracle_pair(values[k], cases[k]["truth"]) for k in partial)
        row["partial_right_count"] = sum(pred[k].count(-1) == 1 for k in partial)
        row["partial_false_complete"] = sum(-1 not in pred[k] for k in partial)
        row["oracle_full"] = sum(
            oracle_pair(values[k], c["truth"]) for k, c in cases.items() if -1 not in c["truth"]
        )
        row["both_swaps"] = swap_check(cases, values)["both"]
        counts[method] = row
    if slots is not None:
        for site in ("edge", "shift_edge"):
            method = "slots_" + site
            for k in cases:
                preds[k][method] = match_slots(scores[site][k], slots[k])
            counts[method] = metrics(cases, ((k, preds[k][method]) for k in cases))
    if "additive" in counts:
        for field in ("oracle_pair", "oracle_full"):
            if counts["additive"][field] != counts["edge"][field]:
                raise ValueError("Additive bias changed a fixed-set pairing")
    paired = {}
    for group in ("partial", "full"):
        changes = dict(rescued=0, broken=0, rescued_with_correct_sets=0, broken_with_correct_sets=0)
        for k, c in cases.items():
            t = c["truth"]
            if (-1 in t) != (group == "partial"):
                continue
            p, q = preds[k]["edge"], preds[k]["shift_edge"]
            if (p == t) == (q == t):
                continue
            name, miss = ("rescued", p) if q == t else ("broken", q)
            changes[name] += 1
            changes[name + "_with_correct_sets"] += same_active_sets(miss, t)
        paired[group] = changes
    return preds, dict(counts=counts, paired=paired)


def score_seed(root, prior, kind, seed, info, base, slots):
    sims = verified_grams(root, prior, kind, seed, info, base)
    scores = {}
    with np.load(prior / kind / "scores.npz") as archived:
        for site in SITES:
            raw = frozen_scores(sims[site], base, info, seed)
            old = archived[site][SEEDS.index(seed)]
            computed = np.stack([raw[k] for k in records(base)])
            if not np.allclose(computed, old, atol=2e-5, rtol=0):
                raise ValueError("Original scores changed")
            one, two, additive = paired_scores(raw, info)
            scores[site] = one
            scores["shift_" + site] = two
            if site == "edge":
                scores["additive"] = additive
    np.savez(root / kind / str(seed) / "scores.npz", **scores)
    return summarize(info, scores, slots)


def summarize(info, scores, slots=None):
    preds, stats = {}, {}
    for family in FAMILIES:
        cases = {k: c for k, c in info["cases"].items() if c["family"] == family}
        values = {
            m: {k: v for k, v in zip(info["cases"], a) if k in cases} for m, a in scores.items()
        }
        p, stats[family] = comparisons(cases, values, slots)
        preds.update(p)
    return preds, stats


def total(rows):
    if isinstance(rows[0], dict):
        return {k: total([r[k] for r in rows]) for k in rows[0]}
    return sum(rows)


def show(kind, seed, stats):
    print(kind, seed, "one -> two, exact / lone / full / oracle-pair", flush=True)
    for family, stat in stats.items():
        print(
            family,
            *[
                tuple(
                    stat["counts"][m][k]
                    for k in ("partial_exact", "missing_owner", "full_exact", "oracle_pair")
                )
                for m in ("edge", "shift_edge")
            ],
            flush=True
        )


def old_geometry(root, info):
    """Fixed v65 decoder of the old cubic shape, independent of both models."""
    counts = {}
    for f in FAMILIES:
        cases = {k: c for k, c in info["cases"].items() if c["family"] == f}
        rows = []
        for key, c in cases.items():
            with Image.open(root / c["frame"]) as im:
                rows.append((key, assign(slope_control(np.asarray(im), c))[0]))
        counts[f] = metrics(cases, rows)
    return counts


def origin_deltas(info, preds):
    """Net gains by underlying assignment over the four repeated interventions."""
    diff = {}
    for key in novel(info):
        c = info["cases"][key]
        t = c["truth"]
        k = c["origin"]
        diff[k] = diff.get(k, 0) + sum(
            int(seed[key]["shift_edge"] == t) - int(seed[key]["edge"] == t)
            for seed in preds.values()
        )
    return diff


def report(root, prior, kinds, seeds):
    info, base = read(root / "design.json"), read(prior / "design.json")
    if digest(root / "calibration/design.json") != digest(prior / "design.json"):
        raise ValueError("Different calibration family")
    check_design(root, info, base)
    models = {}
    for kind in kinds:
        preds, stats = {}, {}
        control = slot_control(root, kind, info)
        old = read(prior / kind / "report.json")["predictions"]
        for s in seeds:
            p, counts = score_seed(root, prior, kind, s, info, base, control["slots"])
            for key, record in old[str(s)].items():
                if any(p["base_" + key][m] != record[m] for m in ("edge", "shift_edge", "input")):
                    raise ValueError("Mismatch with archived prediction")
            preds[str(s)], stats[str(s)] = p, counts
            show(kind, s, counts)
        combined = total(list(stats.values()))
        combined["novel"] = total([combined[f] for f in FAMILIES if f != "base"])
        models[kind] = dict(
            slot_control=control,
            predictions=preds,
            by_seed=stats,
            totals=combined,
            origin_deltas=origin_deltas(info, preds),
        )
        if len(seeds) == len(SEEDS):
            show(kind, "total", combined)
            save(root / kind / "report.json", models[kind])
    if set(seeds) == set(SEEDS) and set(kinds) == set(HEADS):
        save(
            root / "results.json",
            dict(
                seeds=list(SEEDS),
                cases=info["cases"],
                models=models,
                protocol=PROTOCOL,
                geometry=old_geometry(root, info),
            ),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--prior", type=Path, required=True)
    cli.add_argument("--seed", type=int, choices=SEEDS)
    cli.add_argument("--kind", choices=tuple(HEADS))
    args = cli.parse_args()
    report(
        args.root.resolve(),
        args.prior.resolve(),
        [args.kind] if args.kind else HEADS,
        [args.seed] if args.seed else SEEDS,
    )
