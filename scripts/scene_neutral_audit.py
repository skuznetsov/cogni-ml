#!/usr/bin/env python3
"""Recount neutral-pull results from saved predictions, without importing the probe."""

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

CUTS = {
    "halter": ([96, 256, 416], [112, 256, 400]),
    "puff": ([112, 256, 400], [80, 240, 416]),
    "wrap": ([96, 240, 400], [112, 272, 416]),
    "boat": ([112, 272, 416], [96, 240, 400]),
}
LIP = (31 / 160) ** 2 * (3 - 2 * 31 / 160)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def target(case):
    return case["truth"].index(-1) if -1 in case["truth"] else -1


def truth(case):
    if "signed" in case:
        return case["signed"]
    tops, skirts = CUTS[case["cut"]]
    return [(skirts[j] - tops[i]) * LIP if j >= 0 else 0 for i, j in enumerate(case["truth"])]


def choose(values, threshold):
    best = min(range(3), key=lambda i: abs(values[i]))
    return best, best if abs(values[best]) < threshold else -1


def count(cases, table, seeds, keys, late=False):
    rows = [(str(s), k, cases[k], table[str(s)][k]) for s in seeds for k in keys]
    labels = [target(c) for _, _, c, _ in rows]
    best = [p["best"] for _, _, _, p in rows]
    pred = [p["pred"] for _, _, _, p in rows]
    partial = [label >= 0 for label in labels]
    out = {
        "forced": sum(a == b for a, b in zip(best, labels)),
        "accepted": sum(p >= 0 for p in pred),
        "partial": sum(partial),
        "exact": sum(p == label and ok for p, label, ok in zip(pred, labels, partial)),
        "missed": sum(p < 0 and ok for p, ok in zip(pred, partial)),
        "wrong": sum(p >= 0 and p != label and ok for p, label, ok in zip(pred, labels, partial)),
        "false": sum(p >= 0 and not ok for p, ok in zip(pred, partial)),
        "complete": sum(not ok for ok in partial),
    }
    if late:
        groups = defaultdict(list)
        for key in keys:
            groups[cases[key]["upper"]].append(target(cases[key]))
        check(
            all(len(v) == 12 and all(v.count(i) == 3 for i in (0, 1, 2)) for v in groups.values()),
            "late assignments are not identical, balanced 12-way groups",
        )
        check(out["forced"] == 3 * len(groups) * len(seeds), "late forced count changed")
        return out
    signals = [truth(c) for _, _, c, _ in rows]
    values = [p["values"] for _, _, _, p in rows]
    connected = [[i != label if label >= 0 else True for i in range(3)] for label in labels]
    for name, test in (
        ("near", lambda x: abs(x) <= 4),
        ("far", lambda x: abs(x) > 4),
        ("all", lambda x: True),
    ):
        pairs = [
            (a, b)
            for xs, ys, mask in zip(signals, values, connected)
            for a, b, active in zip(xs, ys, mask)
            if active and test(a)
        ]
        out[name] = {"sign": sum(a * b > 0 for a, b in pairs), "n": len(pairs)}
    return out


def assert_counts(saved, raw, where):
    for key, value in raw.items():
        if key == "accepted" and key not in saved:
            continue
        check(saved.get(key) == value, f"{where}.{key}: stored {saved.get(key)!r}, raw {value!r}")


def direction(challenge, fresh, result, seeds):
    stats = {}
    for mode in ("small", "large", "cancel", "reverse"):
        novel = mode == "reverse"
        cases = fresh if novel else challenge
        pairs = sorted(
            {c["group" if novel else "pair"] for c in cases.values() if c["mode"] == mode}
        )
        field, rows = ("curve_reversals" if novel else "reversals"), []
        for seed in seeds:
            for pair in pairs:
                neg, pos = pair + "-neg", pair + "-pos"
                idx, mag = cases[pos]["index"], 8 if novel else abs(cases[pos]["signed"])
                nval = cases[neg]["signed"][idx] if novel else cases[neg]["signed"]
                pval = cases[pos]["signed"][idx] if novel else cases[pos]["signed"]
                check(nval == -mag and pval == mag, f"bad {mode} endpoints {pair}")
                a, b = result[field][str(seed)][neg], result[field][str(seed)][pos]
                x, y = a[idx], b[idx]
                row = [
                    x < y,
                    x < 0 < y,
                    (y - x) / (2 * mag),
                    (abs(x + mag) + abs(y - mag)) / 2,
                    sum(abs(bb - aa) for i, (aa, bb) in enumerate(zip(a, b)) if i != idx) / 2,
                    abs((x + y) / 2),
                ]
                if novel:
                    zero = pair + "-zero"
                    check(cases[zero]["signed"][idx] == 0, f"bad novel neutral {pair}")
                    z = result[field][str(seed)][zero][idx]
                    row += [
                        x < z < y,
                        abs(z),
                        abs(z) < min(abs(x), abs(y)),
                        x < 0 < y and abs(z) <= 2,
                    ]
                rows.append(row)
        stats[mode] = {
            "n": len(rows),
            "ordered": sum(r[0] for r in rows),
            "both_signs": sum(r[1] for r in rows),
            "median_gain": statistics.median(r[2] for r in rows),
            "mae": sum(r[3] for r in rows) / len(rows),
            "spill": sum(r[4] for r in rows) / len(rows),
            "midpoint_bias": sum(r[5] for r in rows) / len(rows),
        }
        if novel:
            stats[mode].update(
                monotonic=sum(r[6] for r in rows),
                zero_mae=sum(r[7] for r in rows) / len(rows),
                closest=sum(r[8] for r in rows),
                both_and_neutral=sum(r[9] for r in rows),
            )
    return stats


def rank(values, label):
    return 1 + sum(abs(v) < abs(values[label]) for i, v in enumerate(values) if i != label)


def paired(cases, models, model, methods, seeds):
    keys = [
        k
        for k, c in cases.items()
        if c["split"] == "test" and c["condition"] == "both" and target(c) >= 0
    ]
    check(len(keys) == 36, f"expected 36 both-condition assignments, found {len(keys)}")
    anchor, out = models[model]["anchored"]["predictions"], {}
    for method in methods:
        pred = models[model][method]["predictions"]
        deltas, gains, losses, ties, correct, base_correct, both_correct = [], 0, 0, 0, 0, 0, 0
        for key in keys:
            label = target(cases[key])
            m = [pred[str(s)][key] for s in seeds]
            a = [anchor[str(s)][key] for s in seeds]
            mok, aok = [p["best"] == label for p in m], [p["best"] == label for p in a]
            deltas.append(
                sum(rank(q["values"], label) - rank(p["values"], label) for p, q in zip(m, a))
                / len(seeds)
            )
            gains += sum(mok) > sum(aok)
            losses += sum(mok) < sum(aok)
            ties += sum(mok) == sum(aok)
            correct += all(mok)
            base_correct += all(aok)
            both_correct += all(x and y for x, y in zip(mok, aok))
        out[method] = {
            "assignments": len(keys),
            "seeds_per_assignment": len(seeds),
            "rank_improved": sum(d > 0 for d in deltas),
            "rank_worsened": sum(d < 0 for d in deltas),
            "rank_tied": sum(d == 0 for d in deltas),
            "mean_rank_gain": sum(deltas) / len(deltas),
            "forced_gains": gains,
            "forced_losses": losses,
            "forced_ties": ties,
            "correct_all_three_seeds": correct,
            "anchored_correct_all_three_seeds": base_correct,
            "both_correct_all_three_seeds": both_correct,
        }
    return out


def raw_paired(cases, methods, comparisons, seeds):
    keys = sorted(k for k, c in cases.items() if c["split"] == "test" and c["condition"] == "both")
    out = {}
    for left, right in comparisons:
        check(left in methods and right in methods, f"paired methods missing: {left}/{right}")
        direction_rows, forced_rows = [], []
        for seed in seeds:
            for key in keys:
                case = cases[key]
                label = target(case)
                actual = truth(case)
                a = methods[left]["predictions"][str(seed)][key]
                b = methods[right]["predictions"][str(seed)][key]
                check(len(a["values"]) == len(b["values"]) == len(actual) == 3, "bad pair width")
                for i, (signal, av, bv) in enumerate(zip(actual, a["values"], b["values"])):
                    if label < 0 or i != label:
                        direction_rows.append((signal * av > 0, signal * bv > 0))
                if label >= 0:
                    forced_rows.append((a["best"] == label, b["best"] == label))

        def tally(rows):
            return {
                "n": len(rows),
                "wins": sum(a and not b for a, b in rows),
                "losses": sum(not a and b for a, b in rows),
                "ties": sum(a == b for a, b in rows),
                "left_correct": sum(a for a, _ in rows),
                "right_correct": sum(b for _, b in rows),
            }

        out[f"{left}_vs_{right}"] = {
            "assignments": len(keys),
            "seeds": len(seeds),
            "direction": tally(direction_rows),
            "forced": tally(forced_rows),
        }
    return out


def selection_stats(levels, cases, keys, selected):
    check(set(selected) == set(keys), "selection case keys mismatch")
    errors, waist_histograms = [[] for _ in range(3)], [[0] * len(levels) for _ in range(3)]
    histogram = [0] * len(levels)
    for key in keys:
        values, actual = selected[key], cases[key].get("drift")
        check(
            isinstance(values, list)
            and isinstance(actual, list)
            and len(values) == len(actual) == 3,
            f"selection/{key}: expected 3 drifts",
        )
        for i, (value, expected) in enumerate(zip(values, actual)):
            check(
                isinstance(value, (int, float)) and math.isfinite(value),
                f"selection/{key}/{i}: non-finite drift",
            )
            check(
                isinstance(expected, (int, float)) and math.isfinite(expected),
                f"truth drift/{key}/{i}: non-finite drift",
            )
            winner = next(
                (j for j, level in enumerate(levels) if math.isclose(value, level, abs_tol=1e-7)),
                None,
            )
            check(winner is not None, f"selection/{key}/{i}: value is not a bank level")
            errors[i].append(abs(value - expected))
            histogram[winner] += 1
            waist_histograms[i][winner] += 1
    return {
        "n": len(keys) * 3,
        "winner_histogram": histogram,
        "natural_drape_mae_px": sum(sum(row) for row in errors) / (len(keys) * 3),
        "per_waist": [
            {
                "waist": i,
                "n": len(row),
                "winner_histogram": {
                    format(level, "g"): waist_histograms[i][j] for j, level in enumerate(levels)
                },
                "natural_drape_mae_px": sum(row) / len(row),
            }
            for i, row in enumerate(errors)
        ],
    }


def pooled_selection_stats(stats, levels):
    per_waist = []
    for waist in range(3):
        rows = [stat["per_waist"][waist] for stat in stats]
        n = sum(row["n"] for row in rows)
        per_waist.append(
            {
                "waist": waist,
                "n": n,
                "winner_histogram": {
                    format(level, "g"): sum(
                        row["winner_histogram"][format(level, "g")] for row in rows
                    )
                    for level in levels
                },
                "natural_drape_mae_px": sum(row["natural_drape_mae_px"] * row["n"] for row in rows)
                / n,
            }
        )
    n = sum(stat["n"] for stat in stats)
    return {
        "n": n,
        "winner_histogram": [
            sum(stat["winner_histogram"][i] for stat in stats) for i in range(len(levels))
        ],
        "natural_drape_mae_px": sum(stat["natural_drape_mae_px"] * stat["n"] for stat in stats) / n,
        "per_waist": per_waist,
    }


def audit_selections(result, cases, seeds):
    levels = result.get("levels")
    expected_levels = list(range(-20, 21, 4))
    check(levels == expected_levels, f"expected ordered bank levels {expected_levels}")
    expected_keys = sorted(
        k for k, c in cases.items() if c["split"] == "test" and c["condition"] == "both"
    )
    check(len(expected_keys) == 48, f"expected 48 combined test cases, found {len(expected_keys)}")
    eval_seeds = [str(s) for s in seeds] + ["clean"]
    check("multi" in result["methods"], "v71 is missing the multi method")
    check(
        "transfer" not in result["methods"] or "upper" in result["methods"], "transfer needs upper"
    )
    out = {}
    for kind, methods in result["models"].items():
        folds = result.get("diagnostics", {}).get(kind, {}).get("folds", {})
        check(set(folds) == set(eval_seeds), f"{kind}: selection fold seeds mismatch")
        for field in ("selection",) + (("transfer_selection",) if "transfer" in methods else ()):
            per_seed, method = {}, "multi" if field == "selection" else "transfer"
            for seed in eval_seeds:
                check(field in folds[seed], f"{kind}/{seed}: missing {field}")
                selected = folds[seed][field]
                raw = selection_stats(levels, cases, expected_keys, selected)
                score = folds[seed].get("scores", {}).get(method)
                check(isinstance(score, dict), f"{kind}/{seed}: missing saved {method} score")
                check(
                    score.get("histogram") == raw["winner_histogram"],
                    f"{kind}/{seed}/{method}: histogram mismatch",
                )
                saved_mae = score.get("drift_mae")
                check(
                    isinstance(saved_mae, (int, float))
                    and math.isfinite(saved_mae)
                    and math.isclose(
                        saved_mae,
                        raw["natural_drape_mae_px"],
                        rel_tol=1e-7,
                        abs_tol=1e-5,
                    ),
                    f"{kind}/{seed}/{method}: drift MAE mismatch",
                )
                per_seed[seed] = raw
            out.setdefault(kind, {})[field] = {
                "noisy": pooled_selection_stats(
                    [per_seed[seed] for seed in eval_seeds[:-1]], levels
                ),
                "clean": per_seed["clean"],
                "per_seed": per_seed,
            }
    return out


def audit(y_dir, w_dir, x_dir):
    y, x, w = (
        read(y_dir / "results.json"),
        read(x_dir / "results.json"),
        read(w_dir / "results.json"),
    )
    old, challenge = (
        read(w_dir / "design.json")["cases"],
        read(w_dir / "challenge/design.json")["cases"],
    )
    fresh = read(x_dir / "design.json")["cases"]
    seeds, methods = [str(s) for s in y["seeds"]], y["methods"]
    check(y["seeds"] == x["seeds"] == w["seeds"], "seed sets differ")
    check(set(y["models"]) == set(x["models"]) == set(w["models"]), "model sets differ")
    check(
        isinstance(methods, list) and len(methods) == len(set(methods)),
        "methods must be a unique list",
    )
    shared = set(methods) & set(x["methods"])
    check("anchored" in shared, "anchored must be present in Y and X")
    eval_seeds = seeds + ["clean"]
    keys = {
        "predictions": {k for k, c in old.items() if c["split"] == "test"},
        "novel": {k for k, c in fresh.items() if c["mode"] == "curve"},
        "reversals": set(challenge),
        "curve_reversals": {k for k, c in fresh.items() if c["mode"] == "reverse"},
    }
    counts, directions, paired_out = {}, {}, {}
    conditions = sorted({c["condition"] for c in old.values() if c["split"] == "test"})
    for model, result in y["models"].items():
        check(set(result) == set(methods), f"{model}: method keys mismatch")
        counts[model], directions[model] = {}, {}
        for method, m in result.items():
            base = result["anchored"]
            counts[model][method], directions[model][method] = {}, {}
            check(
                set(m["thresholds"]) == set(eval_seeds),
                f"{model}/{method}: threshold seeds mismatch",
            )
            for field, expected in keys.items():
                check(
                    set(m[field]) == set(eval_seeds),
                    f"{model}/{method}/{field}: seed keys mismatch",
                )
                for seed in eval_seeds:
                    actual_keys = set(m[field][seed])
                    check(
                        actual_keys == expected == set(base[field][seed]),
                        f"{model}/{method}/{field}/{seed}: key mismatch",
                    )
                    if method in shared:
                        prior = x["models"][model][method]
                        check(
                            actual_keys == set(prior[field][seed]),
                            f"{model}/{method}/{field}/{seed}: differs from X",
                        )
            if method in shared:
                prior = x["models"][model][method]["thresholds"]
                check(
                    all(
                        math.isclose(m["thresholds"][s], prior[s], rel_tol=0, abs_tol=1e-8)
                        for s in eval_seeds
                    ),
                    f"{model}/{method}: thresholds differ from X",
                )
            for seed in eval_seeds:
                for field in ("predictions", "novel"):
                    for key, row in m[field][seed].items():
                        check(
                            (row["best"], row["pred"])
                            == choose(row["values"], m["thresholds"][seed]),
                            f"{model}/{method}/{seed}/{key}: threshold decision mismatch",
                        )
            late = [k for k in keys["predictions"] if old[k]["condition"] == "late"]
            groups = defaultdict(list)
            for key in late:
                groups[old[key]["upper"]].append(key)
            for seed in eval_seeds:
                for group in groups.values():
                    first = m["predictions"][seed][group[0]]
                    check(
                        all(m["predictions"][seed][k] == first for k in group[1:]),
                        f"{model}/{method}/{seed}: late predictions differ",
                    )
            for label in eval_seeds + ["noisy"]:
                run_seeds = seeds if label == "noisy" else [label]
                saved, counts[model][method][label] = m["metrics"][label], {}
                for condition in conditions + ["curve"]:
                    table, design = (
                        (m["novel"], fresh) if condition == "curve" else (m["predictions"], old)
                    )
                    case_keys = (
                        keys["novel"]
                        if condition == "curve"
                        else {k for k in keys["predictions"] if old[k]["condition"] == condition}
                    )
                    raw = count(design, table, run_seeds, sorted(case_keys), condition == "late")
                    assert_counts(saved[condition], raw, f"{model}/{method}/{label}/{condition}")
                    counts[model][method][label][condition] = raw
            for label in eval_seeds + ["noisy"]:
                raw = direction(challenge, fresh, m, seeds if label == "noisy" else [label])
                for mode, values in raw.items():
                    for name, value in values.items():
                        got = m["direction"][label][mode][name]
                        check(
                            math.isclose(got, value, rel_tol=1e-8, abs_tol=1e-7),
                            f"{model}/{method}/{label}/{mode}.{name} differs from raw",
                        )
                directions[model][method][label] = raw
        paired_out[model] = paired(old, y["models"], model, methods, seeds)
    result = {
        "seeds": y["seeds"],
        "methods": methods,
        "shared_methods": sorted(shared),
        "counts": counts,
        "direction": directions,
        "paired_both": paired_out,
    }
    if "levels" in y:
        comparisons = [("multi", method) for method in ("upper", "fixed", "high", "low")]
        if "transfer" in methods:
            comparisons.extend((("transfer", "upper"), ("transfer", "multi")))
        result["selection"] = audit_selections(y, old, seeds)
        result["raw_paired_both_noisy"] = {
            model: raw_paired(old, values, comparisons, seeds)
            for model, values in y["models"].items()
        }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("y", type=Path, help="new graph result directory")
    parser.add_argument("w", type=Path, help="legacy design and challenge directory")
    parser.add_argument("x", type=Path, help="prior graph result directory")
    args = parser.parse_args(argv)
    result = audit(args.y, args.w, args.x)
    path = args.y / "audit.json"
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        f"Audited {len(result['methods'])} methods across {len(result['seeds'])} seeds; wrote {path}"
    )


if __name__ == "__main__":
    main()
