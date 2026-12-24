#!/usr/bin/env python3
"""Independently audit the saved joint forward-response posteriors."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from scene_drape_fixtures import pull as signed_pull
from scene_neutral_audit import audit as neutral_audit
from scene_neutral_audit import raw_paired

DRIFT = list(range(-20, 21, 2))
PULL = list(range(-36, 37))
REQUIRED_METHODS = (
    "forward",
    "inverse",
    "plain",
    "uncrossed",
    "endpoint",
    "anchored",
    "offset",
    "upper",
    "multi",
)
ARCHIVED_METHODS = ("anchored", "upper", "multi", "offset")
TOL = 2e-5


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_archive(result, reference, forward_dir, reference_path):
    """Require the v72 wrapper schema and exact v71 method records."""
    require("levels" not in result, "v72 must not include levels")
    expected_keys = (set(reference) - {"levels"}) | {"axes"}
    require(expected_keys <= set(result), "v72 is missing fields from the v71 result schema")
    require(
        result.get("axes") == {"drift": DRIFT, "pull": PULL},
        "forward axes differ from the required drift/pull grids",
    )
    methods = result.get("methods")
    require(isinstance(methods, list) and len(methods) == len(set(methods)), "invalid methods")
    require(set(REQUIRED_METHODS) <= set(methods), "v72 is missing a required method")
    require(result.get("seeds") == reference.get("seeds"), "v72/v71 seed lists differ")
    require(
        result.get("crossed") == file_digest(forward_dir / "design.json"),
        "crossed design digest mismatch",
    )
    require(
        result.get("baseline") == file_digest(reference_path),
        "v71 baseline digest mismatch",
    )
    require(set(result.get("models", {})) == set(reference.get("models", {})), "model sets differ")
    for model in result["models"]:
        for method in ARCHIVED_METHODS:
            require(method in result["models"][model], f"{model}: missing archived {method}")
            require(method in reference["models"][model], f"v71 {model}: missing {method}")
            require(
                result["models"][model][method] == reference["models"][model][method],
                f"{model}/{method}: archived baseline differs from v71",
            )


def _finite_triple(values, where):
    require(isinstance(values, list) and len(values) == 3, f"{where}: expected 3 values")
    require(
        all(
            isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
            for value in values
        ),
        f"{where}: expected finite numeric values",
    )
    return np.asarray(values, dtype=np.float64)


def _posterior(mass, where):
    try:
        values = np.asarray(mass, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{where}: malformed joint probability") from exc
    require(values.shape == (3, len(DRIFT), len(PULL)), f"{where}: expected mass shape (3,21,73)")
    require(np.isfinite(values).all(), f"{where}: non-finite joint probability")
    require((values >= 0).all(), f"{where}: negative joint probability")
    totals = values.sum(axis=(1, 2))
    require(
        np.all(np.abs(totals - 1.0) <= 2e-6),
        f"{where}: each joint probability must sum to one (got {totals.tolist()})",
    )
    return values / totals[:, None, None], float(np.max(np.abs(totals - 1.0)))


def audit_joint(result, cases, seeds):
    """Recompute posterior means, spreads, sign probability, and drift error."""
    keys = sorted(
        key
        for key, case in cases.items()
        if case.get("split") == "test" and case.get("condition") == "both"
    )
    require(len(keys) == 48, f"expected 48 held both-condition cases, found {len(keys)}")
    eval_seeds = [str(seed) for seed in seeds] + ["clean"]
    diagnostics = result.get("diagnostics", {})
    require(set(diagnostics) == set(result["models"]), "diagnostic/model keys differ")
    drift_axis = np.asarray(DRIFT, dtype=np.float64)[None, :, None]
    pull_axis = np.asarray(PULL, dtype=np.float64)[None, None, :]
    summaries, probability, repeated = {}, {}, {}

    for model, methods in result["models"].items():
        require("forward" in methods, f"{model}: missing forward method")
        folds = diagnostics[model].get("folds", {})
        require(set(folds) == set(eval_seeds), f"{model}: fold seed keys differ")
        repeated[model] = {}
        partial = {k: cases[k]["truth"].index(-1) for k in keys if -1 in cases[k]["truth"]}
        for method, record in methods.items():
            correct = [
                sum(record["predictions"][str(s)][k]["best"] == label for s in seeds)
                for k, label in partial.items()
            ]
            repeated[model][method] = np.bincount(correct, minlength=len(seeds) + 1).tolist()
        per_seed = {}
        max_sum_error = 0.0
        for seed in eval_seeds:
            fold_cases = folds[seed].get("cases", {})
            require(set(fold_cases) == set(keys), f"{model}/{seed}: held case keys differ")
            drift_std, pull_std, correct_sign, drift_error = [], [], [], []
            correlations, near_zero = [], 0
            predictions = methods["forward"].get("predictions", {}).get(seed, {})
            require(
                set(predictions) >= set(keys), f"{model}/{seed}: forward predictions missing cases"
            )
            for key in keys:
                item = fold_cases[key]
                where = f"{model}/{seed}/{key}"
                mass, sum_error = _posterior(item.get("mass"), where)
                max_sum_error = max(max_sum_error, sum_error)
                saved_drift = _finite_triple(item.get("drift"), f"{where}/drift")
                saved_pull = _finite_triple(
                    predictions[key].get("values"), f"{where}/forward values"
                )

                mean_drift = np.sum(mass * drift_axis, axis=(1, 2))
                mean_pull = np.sum(mass * pull_axis, axis=(1, 2))
                require(
                    np.all(np.abs(mean_drift - saved_drift) <= TOL),
                    f"{where}: posterior drift mean differs from saved drift",
                )
                require(
                    np.all(np.abs(mean_pull - saved_pull) <= TOL),
                    f"{where}: posterior pull mean differs from forward predictions",
                )
                second_drift = np.sum(mass * drift_axis**2, axis=(1, 2))
                second_pull = np.sum(mass * pull_axis**2, axis=(1, 2))
                drift_std.append(np.sqrt(np.maximum(0.0, second_drift - mean_drift**2)))
                pull_std.append(np.sqrt(np.maximum(0.0, second_pull - mean_pull**2)))
                # Measure ambiguity within each distribution. A point mass has no correlation.
                covariance = (
                    np.sum(mass * drift_axis * pull_axis, axis=(1, 2)) - mean_drift * mean_pull
                )
                denom = drift_std[-1] * pull_std[-1]
                valid = denom > 1e-8
                correlations.extend((covariance[valid] / denom[valid]).tolist())
                if key in partial:
                    near = np.sum(mass * (np.abs(pull_axis) <= 2), axis=(1, 2))
                    near_zero += int(np.argmax(near) == partial[key])
                truth_drift = _finite_triple(cases[key].get("drift"), f"{where}/truth drift")
                attached_pull = np.asarray(signed_pull(cases[key]), dtype=np.float64)
                require(
                    attached_pull.shape == (3,) and np.isfinite(attached_pull).all(),
                    f"{where}: invalid attached pull truth",
                )
                active = attached_pull != 0
                sign_ok = np.sign(np.asarray(PULL))[None, :] == np.sign(attached_pull)[:, None]
                sign_probability = np.sum(mass * sign_ok[:, None, :], axis=(1, 2))
                correct_sign.extend(sign_probability[active].tolist())
                drift_error.append(np.abs(mean_drift - truth_drift))

            per_seed[seed] = {
                "n": len(keys) * 3,
                "mean_within_waist_correlation": (
                    float(np.mean(correlations)) if correlations else None
                ),
                "correlation_n": len(correlations),
                "near_zero_forced": near_zero,
                "mean_posterior_std": {
                    "drift": float(np.mean(drift_std)),
                    "pull": float(np.mean(pull_std)),
                },
                "posterior_correct_sign_n": len(correct_sign),
                "posterior_correct_sign": float(np.mean(correct_sign)),
                "drift_mae": float(np.mean(drift_error)),
            }

        noisy = [per_seed[str(seed)] for seed in seeds]
        n = sum(row["n"] for row in noisy)
        sign_n = sum(row["posterior_correct_sign_n"] for row in noisy)
        corr_n = sum(row["correlation_n"] for row in noisy)
        summaries[model] = {
            "noisy": {
                "n": n,
                "correlation_n": corr_n,
                "mean_within_waist_correlation": (
                    sum(
                        row["mean_within_waist_correlation"] * row["correlation_n"]
                        for row in noisy
                        if row["correlation_n"]
                    )
                    / corr_n
                    if corr_n
                    else None
                ),
                "near_zero_forced": sum(row["near_zero_forced"] for row in noisy),
                "mean_posterior_std": {
                    field: sum(row["mean_posterior_std"][field] * row["n"] for row in noisy) / n
                    for field in ("drift", "pull")
                },
                "posterior_correct_sign": sum(
                    row["posterior_correct_sign"] * row["posterior_correct_sign_n"] for row in noisy
                )
                / sign_n,
                "posterior_correct_sign_n": sign_n,
                "drift_mae": sum(row["drift_mae"] * row["n"] for row in noisy) / n,
            },
            "clean": per_seed["clean"],
            "per_seed": per_seed,
        }
        probability[model] = {
            "cases_per_fold": len(keys),
            "folds": len(eval_seeds),
            "posterior_distributions": len(keys) * len(eval_seeds) * 3,
            "max_abs_sum_error": max_sum_error,
        }
    return {
        "posterior": summaries,
        "joint_probability": probability,
        "free_correct_seed_histogram": repeated,
    }


def audit(forward_dir, w_dir, x_dir, z_dir):
    result, reference = read(forward_dir / "results.json"), read(z_dir / "results.json")
    verify_archive(result, reference, forward_dir, z_dir / "results.json")
    output = neutral_audit(forward_dir, w_dir, x_dir)
    cases = read(w_dir / "design.json")["cases"]
    comparisons = [("forward", method) for method in result["methods"] if method != "forward"]
    output["archived_baseline_methods"] = list(ARCHIVED_METHODS)
    output["raw_paired_both_noisy"] = {
        model: raw_paired(cases, methods, comparisons, [str(seed) for seed in result["seeds"]])
        for model, methods in result["models"].items()
    }
    output.update(audit_joint(result, cases, result["seeds"]))
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("F", type=Path, help="v72 forward graph result directory")
    parser.add_argument("W", type=Path, help="v68 design directory")
    parser.add_argument("X", type=Path, help="v69 prior graph directory")
    parser.add_argument("Z", type=Path, help="v71 archived baseline directory")
    args = parser.parse_args(argv)
    result = audit(args.F, args.W, args.X, args.Z)
    path = args.F / "audit.json"
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"Saved posterior and paired method checks to {path}")


if __name__ == "__main__":
    main()
