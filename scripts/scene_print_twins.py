"""Test whether a frozen head identifies two different owners in one frame."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import softmax

from scene_pivot_trace import read, save
from scene_print_heads import QUERIES, choose, load, maps
from scene_print_links import HEADS


def transition(q, keys):
    """Conditional attention to four-token sites, normalized over these candidates only."""
    keys = np.concatenate(keys)
    logits = q.astype(float) @ keys.T / np.sqrt(q.shape[1])
    return softmax(logits, axis=-1).reshape(len(q), -1, 4).sum(-1).mean(0)


def two_hop(taps, site):
    """Walk a fixed head through candidate waist patches into the two hems."""
    layer, head = site["layer"], site["head"]

    def tokens(key, slot):
        return taps[key][layer, slot, :, head, :]

    bridges = ["bridge" + str(x) for x in (128, 192, 320, 384)]
    mid = [tokens(s, 1) for s in bridges]
    end = [tokens(s, 1) for s in ("left", "right")]
    onward = np.stack([transition(tokens(s, 0), end) for s in bridges])

    def margin(key):
        p = transition(tokens(key, 0), mid) @ onward
        return np.log(p[1]) - np.log(p[0])

    query = site["query"].split("_minus")[0]
    return margin(query) - (margin("bar") if "minus" in site["query"] else 0.0)


def choices(taps, selected):
    scores = maps(taps, taps)
    direct = np.array([scores[QUERIES.index(s["query"]), s["layer"], s["head"]] for s in selected])
    chain = np.array([two_hop(taps, s) for s in selected])
    return dict(
        global_bodice=float(scores[0].mean()),
        single=float(direct[0]),
        top8=float(direct.mean()),
        two_hop=float(chain[0]),
        two_hop_top8=float(chain.mean()),
    )


def tally(records):
    out = {}
    for key in records[0]:
        margins = np.array([r[key] for r in records])
        out[key] = dict(
            center=int((margins[:, 0] > 0).sum()),
            other=int((margins[:, 1] > 0).sum()),
            both=int((margins > 0).all(1).sum()),
            ordered=int((margins.sum(1) > 0).sum()),
            count=len(records),
            signed_margins=margins.tolist(),
        )
    return out


def score(root, kind):
    selected = read(root / "links" / kind / "selection.json")["sites"]
    base = root / "twins"
    work = base / kind / "trace"
    hashes = read(work / "hashes.json")
    groups = {"clear": [], "covered": []}
    keys = {g: [] for g in groups}
    cases = read(base / "design.json")["cases"]

    # Exploratory re-selection on the two visible sleeveless fixtures only.
    # The long-sleeved examples never enter the ranking, even as negatives.
    def paired(key):
        t = load(work, key, key, kind, hashes)
        return t, dict(t, bodice=t["second"], upper=t["second_upper"])

    train = [k for k, c in cases.items() if "-l2-" in k and not c["covered"]]
    calibration = []
    for key in train:
        for orientation, t in zip((1, -1), paired(key)):
            calibration.append(orientation * cases[key]["sign"] * maps(t, t))
    revised = [
        dict(query=QUERIES[q], layer=layer, head=h) for q, layer, h in choose(np.stack(calibration))
    ]
    fresh = {"clear": [], "covered": []}
    swaps = {}
    for key, c in cases.items():
        t, u = paired(key)
        group = "covered" if c["covered"] else "clear"
        keys[group].append(key)

        def compare(sites):
            a, b = choices(t, sites), choices(u, sites)
            return {s: [c["sign"] * a[s], -c["sign"] * b[s]] for s in a}

        # Keep the center query position fixed and swap only one side of
        # the recorded Q/K score between opposite layouts.
        opposite_key = key.rsplit("-", 1)[0] + ("-right" if c["sign"] < 0 else "-left")
        opposite = load(work, opposite_key, opposite_key, kind, hashes)
        swaps[key] = {}
        for role, q, k in (
            ("intact", t, t),
            ("opposite_q", opposite, t),
            ("opposite_k", t, opposite),
        ):
            raw = maps(q, k) * c["sign"]

            def single(site):
                return float(raw[QUERIES.index(site["query"]), site["layer"], site["head"]])

            swaps[key][role] = dict(
                global_bodice=float(raw[0].mean()),
                wall=float(raw[5].mean()),
                first=single(selected[0]),
                revised=single(revised[0]) if "-l3-" in key else None,
            )
        groups[group].append(compare(selected))
        if "-l3-" in key:
            fresh[group].append(compare(revised))
    save(
        base / kind / "attention.json",
        dict(
            sites=selected,
            keys=keys,
            swaps=swaps,
            recalibrated=dict(
                train=train, sites=revised, **{k: tally(v) for k, v in fresh.items()}
            ),
            **{k: tally(v) for k, v in groups.items()}
        ),
    )


def routing_scores(q, k, selected):
    """Joint preference for crossed over straight, with no answer-dependent sign."""
    second = dict(q, bodice=q["second"], upper=q["second_upper"], wall=q["second_wall"])
    contrast = maps(q, k) - maps(second, k)
    top = [contrast[QUERIES.index(s["query"]), s["layer"], s["head"]] for s in selected]
    return dict(
        global_bodice=float(contrast[0].mean()),
        wall=float(contrast[5].mean()),
        minus_wall=float((contrast[0] - contrast[5]).mean()),
        first_top8=float(np.mean(top)),
    )


def routing_change(straight, crossed, selected):
    """Rescore both orders of an offline Q/K swap. These are not forward patches."""
    start = routing_scores(straight, straight, selected)
    end = routing_scores(crossed, crossed, selected)
    only_q = routing_scores(crossed, straight, selected)
    only_k = routing_scores(straight, crossed, selected)
    return {
        s: dict(
            straight=start[s],
            crossed=end[s],
            delta=end[s] - start[s],
            delta_q=only_q[s] - start[s],
            delta_k=only_k[s] - start[s],
            interaction=end[s] + start[s] - only_q[s] - only_k[s],
        )
        for s in start
    }


def score_crossings(root, kind, repeat=False):
    """Change only the middle ten rows. A fixed positional bias cannot pass a triplet."""
    base = root / "cross"
    work = base / kind / ("trace-repeat" if repeat else "trace")
    hashes = read(work / "hashes.json")
    cases = read(base / "design.json")["cases"]
    previous = read(root / "twins" / kind / "attention.json")
    sets = {"first": previous["sites"], "revised": previous["recalibrated"]["sites"]}
    outer = (np.arange(1024) // 32 < 11) | (np.arange(1024) // 32 >= 21)
    records = {}
    changes = {}
    for key, c in cases.items():
        a = load(work, key, key, kind, hashes)

        def fixed(name):
            return np.fromfile(work / (name + ".sample"), "<f4").reshape(1024, -1)[outer].tobytes()

        if fixed(key) != fixed(c["anchor"]):
            raise ValueError("Unexpected variation outside the routing strip")
        if key != c["anchor"]:
            q0 = load(work, c["anchor"], c["anchor"], kind, hashes)
            changes[key] = routing_change(q0, a, sets["first"])
        b = dict(a, bodice=a["second"], upper=a["second_upper"], wall=a["second_wall"])
        records[key] = np.stack([maps(a, a), -maps(b, b)]) * c["sign"]
    train = [k for k in records if "-l2-" in k]
    test = [k for k in records if "-l3-" in k]
    if repeat:
        sets = read(base / kind / "attention.json")["sites"]
    else:
        selected = choose(np.concatenate([records[k] for k in train]))
        sets["refit"] = [dict(query=QUERIES[i], layer=layer, head=h) for i, layer, h in selected]

    def summarize(keys):
        results = []
        for key in keys:
            x = records[key]
            row = dict(global_bodice=x[:, 0].mean((1, 2)), wall=x[:, 5].mean((1, 2)))
            row["minus_wall"] = row["global_bodice"] - row["wall"]
            for variant, sites in sets.items():
                if variant == "refit" and key in train:
                    continue
                y = np.stack(
                    [x[:, QUERIES.index(s["query"]), s["layer"], s["head"]] for s in sites]
                )
                row[variant] = y[0]
                row[variant + "_top8"] = y.mean(0)
            results.append(row)
        # The first and second clicks stay at x=192 and x=320 in this experiment.
        return {
            name: {{"center": "left", "other": "right"}.get(k, k): v for k, v in item.items()}
            for name, item in tally(results).items()
        }

    save(
        base / kind / ("attention-repeat.json" if repeat else "attention.json"),
        dict(
            seed_offset=1000 if repeat else 0,
            train=train,
            test=test,
            sites=sets,
            fixed_outer_tokens=int(outer.sum()),
            paired_changes=changes,
            sleeveless=summarize(train),
            long_sleeved=summarize(test),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("kind", choices=tuple(HEADS))
    cli.add_argument("--cross", action="store_true")
    cli.add_argument("--repeat", action="store_true")
    args = cli.parse_args()
    if args.cross:
        score_crossings(args.root, args.kind, args.repeat)
    elif args.repeat:
        cli.error("--repeat requires --cross")
    else:
        score(args.root, args.kind)
