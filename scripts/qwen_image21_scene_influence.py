"""Offline Scene Lab hand interventions. All coordinates use the 192px crop."""

import argparse
import json
from pathlib import Path

import numpy as np

from qwen_image21_scene_search import XY, fixtures

HARD = ("ninja22_062", "ninja22_078")
TAPS = ("H11", "H7", "H4", "A3")


def cell(p):
    return int(np.argmin(np.sum((XY - p) ** 2, axis=1)))


def link_requests(req):
    """Follow-up challenge on both visible arms. These sources are oracle joints."""
    subjects, _, test = fixtures()
    follow = {k: [] for k in ("elbows", "donors", "second")}
    for row, donor in zip(req["primary"], req["control"], strict=True):
        ident = row["id"]
        arms = [a for a in subjects[ident]["arms"] if a["clear"]]
        if ident not in test or ident in HARD or len(arms) != 2:
            continue
        elbows = list(dict.fromkeys(cell(a["elbow"]) for a in arms))
        if set(elbows) & set(row["sources"]):
            raise ValueError("palm and elbow overlap")
        follow["elbows"].append(dict(row, sources=elbows))
        follow["donors"].append(dict(donor, sources=elbows))
        follow["second"].append(dict(row, sources=row["sources"] + elbows))
    if len(follow["second"]) != 14:
        raise ValueError("unexpected two-arm subset")
    return follow


def prepare(out):
    subjects, train, test = fixtures()
    order = list(HARD) + [i for i in train + test if i not in HARD]
    donors = sorted(set(subjects) - set(order))
    rng = np.random.default_rng(13031)
    rng.shuffle(donors)
    offsets = rng.permutation(256)
    rows, controls = [], []
    for i, name in enumerate(order):
        arms = [a for a in subjects[name]["arms"] if a["clear"]]
        # In the primary run only the two diagnostic frames have reverse
        # probes. Known joint sources never enter localization features.
        keys = ("palm", "elbow", "shoulder") if name in HARD else ("palm",)
        sources = list(dict.fromkeys(cell(a[k]) for k in keys for a in arms))
        if not sources:
            raise ValueError(name)
        row = dict(id=name, noise_number=int(offsets[i]), sources=sources)
        rows.append(row)
        controls.append(dict(row, id=donors[i]))
    out.mkdir(exist_ok=False, parents=True)
    req = dict(primary=rows, control=controls, hard=rows[:2])
    req.update(link_requests(req))
    for name, data in req.items():
        (out / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")


def load_traces(root, name, requests, seed=17, epsilon=0.1):
    want = [(r, s) for r in requests for s in r["sources"]]
    rows = [
        json.loads(line) for line in (root / f"{name}.jsonl").read_text().splitlines()
    ]
    traces = {}
    for row, (r, s) in zip(rows, want, strict=True):
        key = (r["id"], s)
        if (
            key in traces
            or (row["id"], row["source"]) != key
            or row["noise_number"] != r["noise_number"]
            or row["seed"] != seed
            or row["epsilon"] != epsilon
            or row["zero_checked"] != (r == requests[0])
            or not 0 < row["ms"] < np.inf
            or not 0 < row["rms"] < np.inf
        ):
            raise ValueError(f"invalid trace metadata {name} {key}")
        maps = row["maps"]
        if set(maps) != {*TAPS, "H3"}:
            raise ValueError(f"missing or unexpected tap {key}")
        array = np.asarray(list(maps.values()))
        control = np.asarray(maps["H3"])
        if (
            array.shape != (5, 256)
            or not np.isfinite(array).all()
            or array.min() < 0
            or abs(control[s] - 1) > 1e-5
            or np.count_nonzero(control) != 1
        ):
            raise ValueError(f"bad intervention {key}")
        traces[key] = row
    return traces


def assemble(primary, wrong):
    subjects, train, test = fixtures()
    frames = []
    for ident in train + test:
        arms = [a for a in subjects[ident]["arms"] if a["clear"]]
        maps = {}
        for prefix, rows in [("", primary), ("_wrong_image", wrong)]:
            for tap in TAPS:
                maps[tap + prefix] = [
                    dict(source=s, values=rows[ident, s]["maps"][tap])
                    for s in (cell(a["palm"]) for a in arms)
                ]
        frames.append(dict(id=ident, arms=arms, maps=maps))
    return dict(frames=frames)


def gallery(data, primary, scores, alt):
    frames = []
    for f in data["frames"]:
        ident, arms = f["id"], f["arms"]
        if ident not in HARD:
            continue
        maps = {}
        for tap in ("H7", "H11", "H4", "A3"):
            maps[tap] = [dict(m) for m in f["maps"][tap]]
            if tap in scores:
                predictions = scores[tap]["true"]["frames"][ident]["arms"]
                for m, p in zip(maps[tap], predictions, strict=True):
                    m["predicted"] = p["predicted"]
        for layer in ("H11", "H7"):
            for part in ("elbow", "shoulder"):
                maps[layer + " from " + part] = [
                    dict(source=s, values=primary[ident, s]["maps"][layer])
                    for s in (cell(a[part]) for a in arms)
                ]
        for part in ("palm", "elbow", "shoulder"):
            suffix = "" if part == "palm" else " from " + part
            maps["H7 alternate" + suffix] = [
                dict(source=s, values=alt[ident, s]["maps"]["H7"])
                for s in (cell(a[part]) for a in arms)
            ]
        for layer, rows in maps.items():
            origin = layer.split(" from ")[-1] if " from " in layer else "palm"
            for j, m in enumerate(rows):
                m["responses"] = {
                    part: [m["values"][cell(a[part])] for a in (arms[j], arms[1 - j])]
                    for part in ("palm", "elbow", "shoulder")
                    if part != origin
                }
        frames.append(dict(id=ident, arms=arms, maps=maps))
    return dict(frames=frames)


def inputs(root):
    req = {
        k: json.loads((root / "requests" / f"{k}.json").read_text())
        for k in ("primary", "control", "hard")
    }
    if req["primary"][:2] != req["hard"] or [r["id"] for r in req["hard"]] != list(
        HARD
    ):
        raise ValueError("unexpected hard cases")
    primary = load_traces(root, "primary", req["primary"])
    controls = load_traces(root, "control", req["control"])
    wrong = {}
    ids = {row["id"] for row in req["primary"]}
    for r, donor in zip(req["primary"], req["control"], strict=True):
        if donor["id"] in ids or dict(donor, id=r["id"]) != r:
            raise ValueError("mismatched control")
        for s in r["sources"]:
            wrong[r["id"], s] = controls[donor["id"], s]
    return primary, wrong, req["hard"]


def write(root, name, data):
    (root / f"{name}.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )


def frame_lists(root, frames):
    rows = []
    for file in ("primary", "control"):
        for r in json.loads((root / "requests" / (file + ".json")).read_text()):
            path = frames / (r["id"] + ".png")
            rows.append(
                dict(
                    id=r["id"],
                    pose=str(path.resolve(strict=True)),
                    noise_number=r["noise_number"],
                )
            )
        if file == "primary":
            write(root, "queries", rows)
    write(root, "images", rows)


def peaks(scores, palm=None):
    """Two separated peaks. For blind localization, order by distance to the click."""
    scores = np.asarray(scores, dtype=float).copy()
    if palm is not None:
        distance = np.linalg.norm(XY - palm, axis=1)
        scores[distance <= 18] = -np.inf
    result = []
    for _ in range(2):
        i = int(scores.argmax())
        if not np.isfinite(scores[i]):
            raise ValueError("missing peak")
        result.append(i)
        scores[np.linalg.norm(XY - XY[i], axis=1) <= 18] = -np.inf
    return result if palm is None else sorted(result, key=lambda i: distance[i])


def candidates(root, primary, wrong):
    """Use Q3 maps to propose possible joints before looking at any test clicks."""
    from qwen_image21_scene_search import linear, load, targets, train_labels
    from qwen_image21_scene_influence_readout import summarize

    subjects, train, test = fixtures()
    log = [
        json.loads(line) for line in (root / "queries.jsonl").read_text().splitlines()
    ]
    if [(r["id"], r["noise_number"]) for r in log] != list(
        dict.fromkeys((v["id"], v["noise_number"]) for v in primary.values())
    ) or not log[0]["duplicate_checked"]:
        raise ValueError("mismatched Q3 capture")
    labels = train_labels([targets(subjects[i], False) for i in train])
    scores = linear(load(root, train + test, 3, "q"), labels)
    methods = ("first", "distance", "H7", "H7_wrong", "best_of_two")
    guesses = {key: [] for key in methods}
    samples = []
    for i, name in enumerate(test):
        proposals = [peaks(x) for x in scores[i, 1:3]]
        for arm in subjects[name]["arms"]:
            if not arm["clear"]:
                continue
            samples.append((name, arm, None, None))
            s = cell(arm["palm"])
            picks = {k: [] for k in methods}
            for joint, indices in zip(("elbow", "shoulder"), proposals):
                pts = XY[indices]
                picks["first"].append(pts[0])
                for key, xy in [("distance", arm["palm"]), ("best_of_two", arm[joint])]:
                    picks[key].append(pts[np.linalg.norm(pts - xy, axis=1).argmin()])
                for key, trace in [("H7", primary), ("H7_wrong", wrong)]:
                    v = np.asarray(trace[name, s]["maps"]["H7"]).copy()
                    v[s] = 0
                    picks[key].append(pts[v[indices].argmax()])
            for key in methods:
                guesses[key].append(np.asarray(picks[key]).tolist())
    return {k: summarize(v, samples) for k, v in guesses.items()}


def blind_localization(primary, tap):
    from qwen_image21_scene_influence_readout import summarize

    subjects, _, test = fixtures()
    samples, predictions = [], []
    for name in test:
        for arm in subjects[name]["arms"]:
            if arm["clear"]:
                palm = arm["palm"]
                m = primary[name, cell(palm)]["maps"][tap]
                samples.append((name, arm, None, None))
                predictions.append(XY[peaks(m, palm)].tolist())
    return summarize(predictions, samples)


def known_candidates(primary, wrong, tap):
    """Oracle linkage only. No one-to-one matching constraint across arms."""
    subjects, _, test = fixtures()
    result = {}
    for joint in ("elbow", "shoulder"):
        rows = []
        for ident in test:
            arms = [a for a in subjects[ident]["arms"] if a["clear"]]
            if len(arms) != 2:
                continue
            for j, arm in enumerate(arms):
                s = cell(arm["palm"])
                targets = [a[joint] for a in (arm, arms[1 - j])]
                dest = [cell(p) for p in targets]
                distance = np.linalg.norm(np.subtract(targets, arm["palm"]), axis=1)
                row = dict(id=ident, arm=j, distance=distance.tolist())
                for key, trace in [("response", primary), ("wrong", wrong)]:
                    row[key] = [trace[ident, s]["maps"][tap][i] for i in dest]
                    if ident in HARD:
                        reverse = [trace[ident, i]["maps"][tap][s] for i in dest]
                        row[key + "_reverse"] = reverse
                        row[key + "_mutual"] = np.sqrt(
                            np.multiply(row[key], reverse)
                        ).tolist()
                rows.append(row)

        def hits(group):
            counts = {"n": len(group)}
            for key in sorted(group[0].keys() - {"id", "arm"}):
                sign = -1 if key == "distance" else 1
                counts[key] = sum(sign * (r[key][0] - r[key][1]) > 0 for r in group)
            return counts

        hard = [r for r in rows if r["id"] in HARD]
        # Reverse scores are defined for both joints only in the two hard frames.
        result[joint] = dict(
            heldout=hits(
                [{k: r[k] for k in ("distance", "response", "wrong")} for r in rows]
            ),
            hard=hits(hard),
            cases=rows,
        )
    return result


def stability(root, primary, hard):
    from scipy.stats import spearmanr

    checks = {}
    for name, seed, eps in [
        ("repeat", 17, 0.1),
        ("half", 17, 0.05),
        ("other", 29, 0.1),
    ]:
        alt = load_traces(root, name, hard, seed, eps)
        if any(row["rms"] != primary[key]["rms"] for key, row in alt.items()):
            raise ValueError("source RMS changed")
        if name == "repeat" and any(
            primary[k]["maps"] != v["maps"] for k, v in alt.items()
        ):
            raise ValueError("repeat changed a map")
        checks[name] = {}
        for tap in TAPS:
            corr = []
            for k, row in alt.items():
                a, b = primary[k]["maps"][tap], row["maps"][tap]
                corr.append(spearmanr(np.delete(a, k[1]), np.delete(b, k[1])).statistic)
            checks[name][tap] = dict(
                minimum=float(min(corr)), median=float(np.median(corr)), n=len(corr)
            )
    return checks


def challenge(root, primary, wrong, hard):
    requests = link_requests(
        {
            n: json.loads((root / "requests" / f"{n}.json").read_text())
            for n in ("primary", "control")
        }
    )
    actual = primary | load_traces(root, "elbows", requests["elbows"])
    alt = load_traces(root, "other", hard, 29) | load_traces(
        root, "second", requests["second"], 29
    )
    controls = wrong.copy()
    donors = load_traces(root, "donors", requests["donors"])
    for r, d in zip(requests["elbows"], requests["donors"], strict=True):
        for s in r["sources"]:
            controls[r["id"], s] = donors[d["id"], s]
    # Score both links independently. The whole chain only passes when
    # the clicked palm selects the correct elbow and that elbow selects its shoulder.
    subjects, _, test = fixtures()
    summary = {}
    for label, trace in [
        ("primary", actual),
        ("other", alt),
        ("wrong", controls),
        ("distance", None),
    ]:
        outcomes = {}
        for ident in test:
            arms = [a for a in subjects[ident]["arms"] if a["clear"]]
            if len(arms) != 2:
                continue

            def choose(point, dest):
                points = [a[dest] for a in arms]
                if trace is None:
                    scores = -np.linalg.norm(np.subtract(points, point), axis=1)
                else:
                    values = trace[ident, cell(point)]["maps"]["H7"]
                    scores = [values[cell(p)] for p in points]
                return int(np.argmax(scores)) if scores[0] != scores[1] else None

            choices = []
            for j, arm in enumerate(arms):
                elbow = choose(arm["palm"], "elbow")
                shoulder = choose(arm["palm"], "shoulder")
                upper = choose(arm["elbow"], "shoulder")
                choices.append(
                    dict(
                        elbow=elbow == j,
                        direct_shoulder=shoulder == j,
                        elbow_to_shoulder=upper == j,
                        both=elbow == j and upper == j,
                    )
                )
            outcomes[ident] = choices
        rows = [a for pair in outcomes.values() for a in pair]
        summary[label] = dict(
            n=len(rows),
            hits={k: sum(a[k] for a in rows) for k in rows[0]},
            frames=outcomes,
        )
    return summary


def paired_geometry():
    """A stronger null when both palms, both elbows and both shoulders are given."""
    subjects, _, test = fixtures()
    summary = {}
    for ident in test:
        arms = [a for a in subjects[ident]["arms"] if a["clear"]]
        if len(arms) != 2:
            continue

        def wins(src, dst):
            x = np.array([a[src] for a in arms])
            y = np.array([a[dst] for a in arms])
            return bool(
                np.linalg.norm(x - y, axis=1).sum()
                < np.linalg.norm(x - y[::-1], axis=1).sum()
            )

        summary[ident] = wins("palm", "elbow") and wins("elbow", "shoulder")
    return dict(frames=summary, hits=sum(summary.values()), n=len(summary))


def analyze(root):
    from qwen_image21_scene_influence_readout import run

    primary, wrong, hard = inputs(root)
    checks = stability(root, primary, hard)
    data = assemble(primary, wrong)
    scores = run(data)
    times = [r["ms"] for r in primary.values()]
    results = dict(
        stability=checks,
        paired_geometry=paired_geometry(),
        H7_challenge=challenge(root, primary, wrong, hard),
        primary_pair_ms=dict(
            n=len(times),
            median=float(np.median(times)),
            p95=float(np.percentile(times, 95)),
        ),
        linkage={tap: known_candidates(primary, wrong, tap) for tap in TAPS},
        blind={tap: blind_localization(primary, tap) for tap in TAPS},
        q3_candidates=candidates(root, primary, wrong),
    )
    write(root, "maps", data)
    write(root, "readout", scores)
    write(root, "results", results)
    write(
        root,
        "examples",
        gallery(data, primary, scores, load_traces(root, "other", hard, 29)),
    )
    print(
        json.dumps(
            dict(
                pair_ms=results["primary_pair_ms"],
                elbow=results["linkage"]["H7"]["elbow"]["heldout"],
                H11=scores["H11"]["true"]["heldout"],
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("prepare")
    setup.add_argument("root", type=Path)
    setup.add_argument("frames", type=Path)
    commands.add_parser("analyze").add_argument("root", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.root / "requests")
        frame_lists(args.root, args.frames)
    else:
        analyze(args.root)
