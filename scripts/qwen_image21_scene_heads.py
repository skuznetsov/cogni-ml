"""Offline Qwen Image arm connectivity probes. See docs/latent_scene_memory.md."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from qwen_image21_scene_influence import HARD, cell, load_traces
from qwen_image21_scene_influence_readout import (
    JOINTS,
    fit,
    gaussian,
    geometry,
    predict,
    summarize,
)
from qwen_image21_scene_search import XY, fixtures

LAYERS = (3, 6)
PARTS = ("palm", *JOINTS)
ALL = [(b, h) for b in LAYERS for h in range(32)]


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def visible(subjects, name):
    return [a for a in subjects[name]["arms"] if a["clear"]]


def tap(root, name, layer, field):
    path = root / "taps" / f"{name}.layer{layer}.{field}.f32"
    x = np.fromfile(path, "<f4").reshape(-1, 32, 128)
    if not len(x) or (field != "prefix" and len(x) != 256) or not np.isfinite(x).all():
        raise ValueError(f"bad tap {path}")
    return x


def attention(q, k, prefix):
    """Reference log probabilities. Include valid text keys in the denominator."""
    keys = np.concatenate([k, prefix])
    logits = (q.transpose(1, 0, 2) @ keys.transpose(1, 2, 0)) * np.float32(128**-0.5)
    return logits[:, :, : len(k)] - logsumexp(logits, axis=2, keepdims=True)


def heads_for(heads, block):
    return [h for b, h in heads if b == block]


def maps(root, name, heads=ALL):
    out = []
    for layer in LAYERS:
        ids = heads_for(heads, layer)
        if ids:
            out.append(
                attention(
                    *(tap(root, name, layer, f)[:, ids] for f in ("qr", "kr", "prefix"))
                )
            )
    return np.concatenate(out)


def sym(m):
    return (m + m.swapaxes(-1, -2)) * 0.5


def shell_score(m, source, target):
    dist = np.linalg.norm(XY - XY[source], axis=1)
    keep = abs(dist - dist[target]) <= 6
    keep[[source, target]] = False
    if not keep.any() or source == target:
        raise ValueError("degenerate training link")
    row = m[:, source]
    background = row[:, keep]
    return np.clip(
        (row[:, target] - background.mean(1)) / np.maximum(background.std(1), 1e-5),
        -3,
        3,
    )


def choose(scores, rms):
    chosen = []
    control = []
    for i in range(len(LAYERS)):
        start = i * 32
        order = np.argsort(-scores[start : start + 32], kind="stable") + start
        best = order[:2].tolist()
        available = order[2:].tolist()
        for idx in best:
            match = min(available, key=lambda j: abs(rms[j] - rms[idx]))
            available.remove(match)
            chosen.append(ALL[idx])
            control.append(ALL[match])
    return chosen, control


def selection(root, subjects, train):
    if set(HARD) & set(train):
        raise ValueError("test frame in head selection")
    links = [
        (i, cell(a[u]), cell(a[v]))
        for i, name in enumerate(train)
        for a in visible(subjects, name)
        for u, v in zip(PARTS, PARTS[1:])
    ]
    # [training image, annotated link, head]. Same positions in other training
    # images are a negative control for fixed rotary / spatial preferences.
    ranks = []
    energy = []
    for name in train:
        m = sym(maps(root, name))
        ranks.append([shell_score(m, s, t) for _, s, t in links])
        energy.append(
            np.concatenate(
                [np.mean(tap(root, name, b, "av") ** 2, axis=(0, 2)) for b in LAYERS]
            )
        )
    ranks = np.asarray(ranks)

    def score(keep):
        deltas = [
            ranks[i, j] - ranks[[k for k in keep if k != i], j].mean(0)
            for j, (i, _, _) in enumerate(links)
            if i in keep
        ]
        return np.mean(deltas, axis=0), np.sqrt(
            np.mean(np.asarray(energy)[keep], axis=0)
        )

    ids = list(range(len(train)))
    scores, rms = score(ids)
    chosen, control = choose(scores, rms)
    folds = [choose(*score([j for j in ids if j != i]))[0] for i in ids]
    return dict(
        train=train,
        links=len(links),
        chosen=chosen,
        control=control,
        heads=[
            dict(
                block=b,
                head=h,
                score=float(scores[j]),
                rms=float(rms[j]),
                folds=sum((b, h) in f for f in folds),
            )
            for j, (b, h) in enumerate(ALL)
        ],
    )


def requests(old):
    subjects, _, test = fixtures()
    out = []
    for r in read(old / "requests/primary.json"):
        arms = visible(subjects, r["id"])
        if r["id"] in test and len(arms) == 2:
            sources = [cell(a[k]) for k in PARTS[:2] for a in arms]
            if len(set(sources)) != 4:
                raise ValueError("overlapping source cells")
            out.append(dict(r, sources=sources))
    if len(out) != 16:
        raise ValueError("missing paired frames")
    return out


def select(old, root):
    validate_capture(root, old)
    subjects, train, _ = fixtures()
    result = selection(root, subjects, train)
    save(root / "selection.json", result)
    save(root / "patch-requests.json", requests(old))
    save(root / "selected-heads.json", result["chosen"])
    save(root / "control-heads.json", result["control"])
    print(result["chosen"], result["control"])


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-7)


def descriptors(root, name, heads):
    pieces = []
    for b in LAYERS:
        for field in ("q", "k", "av"):
            v = tap(root, name, b, field)[:, heads_for(heads, b)]
            pieces.append(unit(v - v.mean(axis=0)).reshape(256, -1))
    return np.concatenate(pieces, axis=1)


def basis(features, labels):
    """Spatial contrasts of local part descriptors versus their surroundings."""
    rows = []
    for name, arms in labels.items():
        for arm in arms:
            for p in PARTS:
                delta = XY - arm[p]
                distances = np.linalg.norm(delta, axis=1)
                near = gaussian(delta, 8)
                ring = (distances >= 24) & (distances <= 48)
                rows.append(
                    unit((near / near.sum() - ring / ring.sum()) @ features[name])
                )
    _, s, vt = np.linalg.svd(rows, full_matrices=False)
    return vt.T.astype(np.float32), s


def features(palm, links=None, projected=None):
    """Prediction requires one click. Other joints are training labels only."""
    palm = np.asarray(palm)
    source = cell(palm)
    cols = [geometry(palm)]
    if links is not None:
        # Treat incoming and outgoing edges separately. Mask the click
        # in both directions to avoid the much larger self logit.
        edges = np.concatenate([links[:, source, :], links[:, :, source]], axis=0).T
        keep = np.arange(len(edges)) != source
        mu = edges[keep].mean(0)
        sd = edges[keep].std(0)
        edges = np.clip((edges - mu) / np.maximum(sd, 1e-6), -4, 4)
        edges[source] = 0
        cols.append(edges)
    if projected is not None:
        cols.extend((projected, projected * projected[source]))
    return np.concatenate(cols, axis=1)


def validate_capture(root, old):
    primary, control = [
        read(old / f"requests/{key}.json") for key in ("primary", "control")
    ]
    donors = {}
    for p, d in zip(primary, control, strict=True):
        if dict(p, id=d["id"]) != d:
            raise ValueError("bad donor pairing")
        donors[p["id"]] = d["id"]
    if set(donors) & set(donors.values()) or len(set(donors.values())) != len(primary):
        raise ValueError("donor reuse")
    log = [json.loads(s) for s in (root / "capture.jsonl").read_text().splitlines()]
    requested = {r["id"]: r["noise_number"] for r in primary + control}
    if (
        len(log) != len(requested)
        or {r["id"]: r["noise_number"] for r in log} != requested
    ):
        raise ValueError("capture mismatch")
    for i, r in enumerate(log):
        if (
            not r["prefix_cache_hit"]
            or r["duplicate_checked"] != (i == 0)
            or not 0 < r["ms"] < np.inf
            or any(
                tap(root, r["id"], b, "prefix").shape[0] != r["prefix_rows"]
                for b in LAYERS
            )
        ):
            raise ValueError("bad capture metadata")
    return donors, [r["ms"] for r in log if r["id"] in donors]


def link_scores(subjects, test, score):
    # A separate, much easier task. Both candidate positions are given.
    detail = []
    for name in test:
        arms = visible(subjects, name)
        if len(arms) != 2:
            continue
        for arm, other in (arms, arms[::-1]):
            row = dict(id=name, palm=arm["palm"])
            for u, v in zip(PARTS, PARTS[1:]):
                s, t, f = [cell(p) for p in (arm[u], arm[v], other[v])]
                row[v] = float(score(name, s, t) - score(name, s, f))
            detail.append(row)
    x = np.array([[r[k] for k in JOINTS] for r in detail])
    if not np.isfinite(x).all():
        raise ValueError("nonfinite link")
    return dict(
        n=len(detail),
        hits=(x > 0).sum(0).tolist(),
        both=int((x > 0).all(1).sum()),
        mean_margin=x.mean(0).tolist(),
        detail=detail,
    )


def segment_prior(arms):
    # Resolve left/right by continuing the forearm's horizontal direction.
    # Fit on the nine training arms. Keep one grid step of uncertainty.
    offsets = []
    for a in arms:
        direction = 1 if a["elbow"][0] >= a["palm"][0] else -1
        offsets.append((np.array(a["shoulder"]) - a["elbow"]) * [direction, 1])
    return np.mean(offsets, axis=0), np.std(offsets, axis=0) ** 2 + 12**2


def relative_edges(links):
    """Reciprocal edge strength relative to the same token-distance bin."""
    dist = np.linalg.norm(XY[:, None] - XY[None], axis=2)
    bins = np.rint(dist / 12).astype(int)
    idx = (bins + np.arange(256)[:, None] * (bins.max() + 1)).ravel()
    count = np.bincount(idx)[idx]
    logp = sym(links.mean(0)).ravel().astype(np.float64)
    centered = logp - np.bincount(idx, logp)[idx] / count
    var = np.bincount(idx, centered**2)[idx] / count
    return np.clip(centered / np.sqrt(var + 1e-6), -3, 3).reshape(256, 256)


def paired_maps(scores, palm, prior, edge=None):
    """Max-marginals over all elbow and shoulder cells, with one shared mode."""
    mean, var = prior
    dx = XY[None, :, 0] - XY[:, None, 0]
    dy = XY[None, :, 1] - XY[:, None, 1]
    sign = np.where(XY[:, 0:1] >= palm[0], 1, -1)
    penalty = ((sign * dx - mean[0]) ** 2 / var[0] + (dy - mean[1]) ** 2 / var[1]) / 2
    pair = scores[:, 0, None] + scores[None, :, 1] - 0.1 * penalty
    if edge is not None:
        pair += 0.05 * edge
    return np.stack([pair.max(1), pair.max(0)], axis=1)


def localize(model, palm, links=None, z=None, prior=None, edge=None):
    if np.shape(palm) != (2,) or not np.all(
        (np.asarray(palm) >= 0) & (np.asarray(palm) <= 191)
    ):
        raise ValueError("click outside the 192 px crop")
    mean, scale, weights = model
    scores = ((features(palm, links, z) - mean) / scale) @ weights
    if prior is not None:
        scores = paired_maps(scores, palm, prior, edge)
    return predict((0, 1, np.eye(2)), scores), scores


def click(root, name, palm, paired):
    """Standalone replay. No fixture lookup, elbow candidates or test fitting."""
    if not name or not all(c.isalnum() or c in "_-" for c in name):
        raise ValueError("bad capture ID")
    with np.load(root / "readout.npz") as saved:
        heads = saved["heads"].tolist()
        model = tuple(saved[k] for k in ("mean", "scale", "weights"))
        links = maps(root, name, heads)
        z = descriptors(root, name, heads) @ saved["basis"]
        points, _ = localize(model, palm, links, z, saved["prior"] if paired else None)
    return dict(zip(JOINTS, points))


def strict_hits(predictions, samples):
    """Check assignment as well as radius where both arms are labelled."""
    frames = {}
    for pred, (i, a, _, _) in zip(predictions, samples, strict=True):
        frames.setdefault(i, []).append((pred, a))
    count = 0
    pairs = []
    for name, arms in frames.items():
        for n, (pred, arm) in enumerate(arms):
            err = np.linalg.norm(np.array(pred) - [arm[k] for k in JOINTS], axis=1)
            count += int(np.all(err <= 12))
            if len(arms) == 2:
                other = arms[1 - n][1]
                foil = np.linalg.norm(
                    np.array(pred) - [other[k] for k in JOINTS], axis=1
                )
                pairs.append(
                    dict(
                        id=name,
                        palm=arm["palm"],
                        within=(err <= 12).tolist(),
                        closer=(err < foil).tolist(),
                    )
                )
    both = [all(r["within"]) and all(r["closer"]) for r in pairs]
    return dict(
        both=count,
        paired_n=len(pairs),
        paired_strict=sum(both),
        paired_within=sum(all(r["within"]) for r in pairs),
        details=pairs,
    )


def evaluate(old, root):
    subjects, train, test = fixtures()
    donors, ms = validate_capture(root, old)
    sel = read(root / "selection.json")
    if sel["train"] != train or set(train + test) != set(donors):
        raise ValueError("stale selection or capture")
    selected, control = sel["chosen"], sel["control"]
    groups = {"Selected": selected, "Matched": control}
    labels = {i: visible(subjects, i) for i in train}
    train_rows = [(i, a) for i in train for a in labels[i]]
    test_rows = [(i, a) for i in test for a in visible(subjects, i)]
    related = {}
    result = {
        "n_train": len(train_rows),
        "n_test": len(test_rows),
        "capture_median_ms": float(np.median(ms)),
        "capture_p90_ms": float(np.percentile(ms, 90)),
        "localization": {},
        "association": related,
    }
    examples = {i: [] for i in HARD}
    for i, a in test_rows:
        if i in examples:
            examples[i].append(dict(**{k: a[k] for k in PARTS}, methods={}))
    y = [
        np.stack([gaussian(XY - a[k], 12) for k in JOINTS], axis=1)
        for _, a in train_rows
    ]
    samples = [(i, a, None, None) for i, a in test_rows]
    # Cache one set of taps per image, shared by all clicks and readouts.
    all_avg = {}
    selected_maps = {}
    for name in train + test:
        m = maps(root, name)
        all_avg[name] = sym(m.mean(0))
        selected_maps[name] = m[[ALL.index(tuple(h)) for h in selected]]
    related["Mean of 64"] = link_scores(
        subjects, test, lambda i, s, t: all_avg[i][s, t]
    )
    related["Distance"] = link_scores(
        subjects, test, lambda i, s, t: -np.linalg.norm(XY[s] - XY[t])
    )
    prior = segment_prior([a for _, a in train_rows])

    def run(
        method, links=None, z=None, wrong=False, model=None, paired=False, edge=False
    ):
        def x(i, palm):
            return features(palm, links[i] if links else None, z[i] if z else None)

        if model is None:
            if wrong:
                raise ValueError("wrong image must reuse the actual readout")
            model = fit([x(i, a["palm"]) for i, a in train_rows], y)
        predictions = []
        cursor = {i: 0 for i in HARD}
        for i, a in test_rows:
            name = donors[i] if wrong else i
            pred, scores = localize(
                model,
                a["palm"],
                links[name] if links else None,
                z[name] if z else None,
                prior if paired else None,
                relative_edges(links[name]) if edge else None,
            )
            predictions.append(pred)
            if i in HARD:
                item = {j: pred[k] for k, j in enumerate(JOINTS)}
                item.update(
                    {j + "_map": scores[:, k].tolist() for k, j in enumerate(JOINTS)}
                )
                examples[i][cursor[i]]["methods"][method] = item
                cursor[i] += 1
        summary = summarize(predictions, samples)
        summary.update(strict_hits(predictions, samples))
        result["localization"][method] = summary
        return model

    for group, heads in groups.items():
        full = group == "Selected"
        ids = train + test + ([donors[i] for i in test] if full else [])
        links = selected_maps if full else {}
        for name in ids:
            if name not in links:
                links[name] = maps(root, name, heads)
        agg = {i: sym(m.mean(0)) for i, m in links.items()}
        related[group] = link_scores(subjects, test, lambda i, s, t: agg[i][s, t])
        if full:
            related["Wrong view"] = link_scores(
                subjects, test, lambda i, s, t: agg[donors[i]][s, t]
            )
        f = {i: descriptors(root, i, heads) for i in ids}
        axes, singular = basis(f, labels)
        z = {i: m @ axes[:, :8] for i, m in f.items()}
        model = run(group + " + rank 8", links, z)
        if not full:
            run("Paired matched", links, z, model=model, paired=True)
        if full:
            geom = run("Geometry")
            run("Paired geometry", model=geom, paired=True)
            run("Paired rank 8", links, z, model=model, paired=True)
            run("Paired rank 8 + link", links, z, model=model, paired=True, edge=True)
            run("Selected attention", links)
            run("Rank 8 features", z=z)
            run("Wrong view", links, z, True, model)
            run("Paired wrong view", links, z, True, model, paired=True)
            for k in (2, 16):
                run(
                    f"Selected + rank {k}",
                    links,
                    {i: m @ axes[:, :k] for i, m in f.items()},
                )
            rng = np.random.default_rng(131)
            rand = np.linalg.qr(rng.normal(size=(axes.shape[0], 8)))[0].astype(
                np.float32
            )
            run("Selected + random 8", links, {i: m @ rand for i, m in f.items()})
            run(
                "Selected + axes 9–16",
                links,
                {i: m @ axes[:, 8:16] for i, m in f.items()},
            )
            np.savez(
                root / "readout.npz",
                basis=axes[:, :8],
                heads=selected,
                prior=prior,
                mean=model[0],
                scale=model[1],
                weights=model[2],
            )
            result["contrast_energy_rank8"] = float(
                np.sum(singular[:8] ** 2) / np.sum(singular**2)
            )
            for key, spatial in (("cached", None), ("paired", prior)):
                times = []
                for _ in range(5):
                    for i, a in test_rows:
                        start = time.perf_counter_ns()
                        localize(model, a["palm"], links[i], z[i], spatial)
                        times.append((time.perf_counter_ns() - start) / 1e6)
                result[key + "_click_median_ms"] = float(np.median(times))
    save(
        root / "examples.json",
        dict(
            frames=[dict(id=i, arms=examples[i]) for i in HARD],
            heads=[f"B{b} · H{h:02d}" for b, h in selected],
        ),
    )
    save(root / "results.json", result)


def response_change(subjects, test, base, trial):
    """Geometric mean gain at both candidates and equally distant background cells."""
    result = {}
    for src, dst in zip(PARTS, PARTS[1:]):
        changes = []
        for name in test:
            arms = visible(subjects, name)
            if len(arms) != 2:
                continue
            for own, other in (arms, arms[::-1]):
                source = cell(own[src])
                targets = [cell(a[dst]) for a in (own, other)]
                d = np.linalg.norm(XY - XY[source], axis=1)
                key = (name, source)
                delta = np.log(
                    np.array(trial[key]["maps"]["H7"]) / base[key]["maps"]["H7"]
                )
                shell = []
                for target in targets:
                    keep = abs(d - d[target]) <= 6
                    keep[[source, *targets]] = False
                    if not keep.any():
                        raise ValueError("empty distance control")
                    shell.append(delta[keep].mean())
                changes.append([*delta[targets], *shell])
        gains = np.expm1(np.mean(changes, axis=0)) * 100
        result[dst] = dict(
            zip(
                ("own_pct", "other_pct", "own_shell_pct", "other_shell_pct"),
                gains.tolist(),
            )
        )
    return result


def patch_direction(old, root, seed):
    subjects, _, test = fixtures()
    selected = read(root / "selection.json")
    req = requests(old)
    if req != read(root / "patch-requests.json"):
        raise ValueError("unexpected patch source")
    baseline = {}
    for name, req_name in (
        [("primary", "primary"), ("elbows", "elbows")]
        if seed == 17
        else [("other", "hard"), ("second", "second")]
    ):
        baseline.update(
            load_traces(old, name, read(old / f"requests/{req_name}.json"), seed)
        )
    runs = {"Baseline": baseline}
    for key, tag in (("chosen", "selected"), ("control", "control")):
        raw = load_traces(
            root, "patch-" + tag + ("" if seed == 17 else "-29"), req, seed
        )
        for pair, r in raw.items():
            ref = baseline[pair]
            if (
                r["heads"] != selected[key]
                or r["rms"] != ref["rms"]
                or r["maps"]["H3"] != ref["maps"]["H3"]
            ):
                raise ValueError(f"patch mismatch {pair}")
        runs[tag] = raw
    result = {}
    for tag, rows in runs.items():

        def score(i, s, t):
            return np.log(rows[i, s]["maps"]["H7"][t])

        result[tag] = link_scores(subjects, test, score)
        if tag != "Baseline":
            result[tag].update(compare(result["Baseline"], result[tag]))
            result[tag]["change"] = response_change(subjects, test, baseline, rows)
    return result


def patch(old, root):
    save(
        root / "patch.json",
        {str(seed): patch_direction(old, root, seed) for seed in (17, 29)},
    )


def compare(reference, trial):
    """Count paired changes by frame to avoid treating arms as independent."""
    delta = {}
    for ref, row in zip(reference["detail"], trial["detail"], strict=True):
        if row["id"] != ref["id"] or row["palm"] != ref["palm"]:
            raise ValueError("mismatched arms")
        delta.setdefault(row["id"], []).append([row[k] - ref[k] for k in JOINTS])
    effects = np.array([np.mean(v, 0) for v in delta.values()])
    return dict(
        mean_change=effects.mean(0).tolist(),
        weaker_frames=(effects < 0).sum(0).tolist(),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    routines = {"select": select, "evaluate": evaluate, "patch": patch}
    for command in routines:
        parser = commands.add_parser(command)
        parser.add_argument("previous", type=Path)
        parser.add_argument("output", type=Path)
    parser = commands.add_parser("click")
    parser.add_argument("output", type=Path)
    parser.add_argument("frame")
    parser.add_argument("palm", nargs=2, type=float)
    parser.add_argument("--paired", action="store_true")
    args = cli.parse_args()
    if args.command == "click":
        print(
            json.dumps(
                click(args.output, args.frame, args.palm, args.paired), allow_nan=False
            )
        )
    else:
        routines[args.command](args.previous, args.output)
