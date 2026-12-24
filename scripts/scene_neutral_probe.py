"""Learn a zero-pull waist reference from an isolated, undeformed upstream view."""

import argparse
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

import scene_drape_probe as drape
import scene_pull_probe as pull
from scene_bodice_probe import load_fields, target
from scene_drape_fixtures import pull as signed_pull
from scene_pivot_trace import SIGMA, digest, read, save
from scene_print_trio import SEEDS
from scene_pull_fixtures import validate

BASELINES = ("anchored", "stable")
METHODS = (*BASELINES, "offset", "blank", "separate", "upper", "upper_stable")
CONTEXTS = ("upper", "blank", "separate")


def above(tops):
    axis = np.subtract(tops[2], tops[0])
    dx, dy = axis / np.linalg.norm(axis)
    return np.asarray(tops) - 32 * np.array([-dy, dx])


def context_inputs(info, inputs, rows, mode):
    """Expose neither the full treatment field nor any of the target fields."""
    if mode not in CONTEXTS:
        raise ValueError("Unknown context")
    keys = {k for _, k in rows}
    near = {k: (info["blank"] if mode == "blank" else info["upper"][k], inputs[k][1]) for k in keys}
    far = {k: (n, above(t)) for k, (n, t) in near.items()}
    if mode == "separate":
        rows = [(s if s == "clean" else str(int(s) + 1000003), k) for s, k in rows]
    return near, far, rows


def context(fields, info, inputs, rows, mode, project):
    near, far, grid = context_inputs(info, inputs, rows, mode)
    # Encode each unique view/pose/grid once. The index carries no predictive input.
    idx, select, unique = {}, [], []
    for s, k in grid:
        name, tops = near[k]
        identity = (s, name, np.asarray(tops).tobytes())
        if identity not in idx:
            idx[identity] = len(unique)
            unique.append((s, k))
        select.append(idx[identity])
    first, second = [project(pull.observed(fields, v, unique)) for v in (near, far)]
    return torch.cat((first, second), dim=1).view(len(unique), 3, -1)[select].flatten(0, 1)


def network(width):
    return nn.Sequential(nn.Linear(2 * width, 128), nn.SiLU(), nn.Linear(128, width + 1))


def fit_reference(ctx, rest, drift, epochs=160):
    """Predict a residual over the masked waist and an auxiliary drape in pixels."""
    torch.manual_seed(700217)
    width = rest.shape[1]
    net = network(width)
    optim = torch.optim.AdamW(net.parameters(), lr=0.003)
    center = ctx.mean(0)
    scale = (ctx - center).square().mean().sqrt().clamp_min(1e-5)
    diff = rest - ctx[:, :width]
    bias = diff.mean(0)
    features = (ctx - center) / scale
    labels = torch.as_tensor(drift.ravel() / pull.SCALE, dtype=torch.float32)
    for _ in range(epochs):
        optim.zero_grad(set_to_none=True)
        y = net(features)
        loss = (y[:, :width] + bias - diff).square().mean() + 0.02 * (
            y[:, -1] - labels
        ).square().mean()
        loss.backward()
        optim.step()
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite neutral loss")
    return dict(center=center, scale=scale, bias=bias, weights=net.state_dict())


@torch.no_grad()
def reference(ctx, pack, *, constant=False):
    width = len(pack["bias"])
    baseline = ctx[:, :width] + pack["bias"]
    if constant:
        return baseline, torch.zeros(len(ctx))
    net = network(width)
    net.load_state_dict(pack["weights"])
    estimates = net.eval()((ctx - pack["center"]) / pack["scale"])
    return baseline + estimates[:, :width], estimates[:, -1] * pull.SCALE


def head(state):
    h = pull.network(pull.WIDTH)
    h.load_state_dict(state)
    return h.eval()


def replay_prior(out, seed, names, values, threshold):
    archived = {}
    for section in ("predictions", "novel", "curve_reversals", "reversals"):
        archived.update(
            {k: v["values"] if isinstance(v, dict) else v for k, v in out[section][seed].items()}
        )
    if (
        set(archived) != set(names)
        or threshold != out["thresholds"][seed]
        or not np.allclose([archived[k] for k in names], values, atol=2e-5, rtol=0)
    ):
        raise ValueError("Archived readout failed replay")


def lower_bound(meta, old):
    """Optimistic L1 floor even for a lookup table given the evaluation labels."""
    groups = defaultdict(list)
    for k, c in old.items():
        if c["split"] == "test" and c["condition"] == "both":
            for j, shift in enumerate(c["drift"]):
                groups[meta["upper"][k], tuple(map(tuple, c["tops"])), j].append(shift)
    errors = [abs(x - np.median(v)) for v in groups.values() for x in v]
    return dict(
        groups=len(groups),
        n=len(errors),
        ambiguous=sum(len(set(v)) > 1 for v in groups.values()),
        floor=float(np.mean(errors)),
        flat=float(np.mean([abs(x) for v in groups.values() for x in v])),
    )


def diagnose(paired, observed, estimate, predicted_drift, drift):
    residual, truth = observed - estimate, observed - paired
    return dict(
        rmse=float((estimate - paired).square().mean().sqrt()),
        residual_cosine=float(
            nn.functional.cosine_similarity(residual.flatten(), truth.flatten(), dim=0)
        ),
        drift_mae=float(np.abs(predicted_drift.numpy() - drift.ravel()).mean()),
    )


def oracle_control(train_delta, signed, test_delta, cases):
    """Paired-data diagnostic only. Never use it to choose or calibrate a readout."""
    model = pull.fit_head(train_delta, signed, "anchored")
    values = pull.predict(model, test_delta)
    truth = np.stack([signed_pull(c) for c in cases.values()])
    active = np.asarray([c["truth"] for c in cases.values()]) >= 0
    top = np.array([target(c) for c in cases.values()])
    right = truth * values > 0
    return dict(
        forced=int((np.abs(values).argmin(1) == top).sum()),
        sign=int(right[active].sum()),
        near=int(right[active & (np.abs(truth) <= 4)].sum()),
        zero_mae=float(np.abs(values[~active]).mean()),
        predictions=dict(zip(cases, values.tolist(), strict=True)),
    )


def leakage(fields, inputs, extra, meta):
    """A registered upstream window from the ordinary full field is not isolated."""
    changes = []
    for k, c in extra.items():
        if c["mode"] != "cancel" or c["signed"] < 0:
            continue
        pair = [c["pair"] + "-" + s for s in ("neg", "pos")]
        if len({meta["upper"][p] for p in pair}) != 1:
            raise ValueError("Different isolated inputs for one intervention")
        a, b = [
            drape.registered(fields[inputs[p][0]], above(inputs[p][1]))[c["index"]] for p in pair
        ]
        changes.append(float(np.sqrt(np.mean((a - b) ** 2))))
    return dict(
        pairs=len(changes), changed=sum(v > 0 for v in changes), rms_mean=float(np.mean(changes))
    )


def fold(folder, prior_folder, fields, isolated, meta, inputs, old, extra, fresh, seed, result):
    fit, cal, test, novel = pull.split(fresh, old, seed)
    even = [(s, k) for s, k in cal if int(old[k]["pair"].split("-")[-1]) % 2 == 0]
    even.sort(key=lambda sk: (sk[0], old[sk[1]]["pair"], old[sk[1]]["condition"]))
    cal = [(s, k) for s, k in cal if int(old[k]["pair"].split("-")[-1]) % 2 == 1]
    labels = [target(old[k]) for _, k in cal]
    names = test + list(extra) + novel
    rows = fit + even + cal + [(seed, k) for k in names]
    n, m, h = np.cumsum([len(fit), len(even), len(cal)]) * 3
    pack = torch.load(prior_folder / f"pull-{seed}.pt", map_location="cpu", weights_only=True)

    def project(x):
        return pull.project(x, pack["center"].numpy(), pack["basis"].numpy())

    z = project(pull.observed(fields, inputs, rows))
    total = pull.predict(head(pack["heads"]["total"]), z[h:])
    for method in BASELINES:
        v = pull.predict(head(pack["heads"][method]), z[h:])
        replay_prior(result[method], seed, names, v, pack["thresholds"][method])
    signed = np.asarray([fresh[k]["signed"] for _, k in fit])
    drift = np.asarray([fresh[k]["drift"] for _, k in fit])

    def paired(group):
        targets = {k: (meta["neutral"][k], inputs[k][1]) for _, k in group}
        return project(pull.observed(isolated, targets, group))

    rest = paired(fit)
    checkpoint = dict(center=pack["center"], basis=pack["basis"], refs={}, heads={}, thresholds={})
    outputs = {}
    for mode in CONTEXTS:
        ctx = context(isolated, meta, inputs, rows, mode, project)
        ref = fit_reference(ctx[:n], rest, drift)
        checkpoint["refs"][mode] = ref
        for method in ("upper", "offset", "upper_stable") if mode == "upper" else (mode,):
            estimate, nuisance = reference(ctx, ref, constant=method == "offset")
            delta = z - estimate
            matched = delta[n:m] if method == "upper_stable" else None
            model = pull.fit_head(delta[:n], signed, "anchored", matched=matched)
            limit = drape.absolute_cutoff(-np.abs(pull.predict(model, delta[m:h])), labels)
            values = pull.predict(model, delta[h:])
            pull.put(result[method], seed, values, total, limit, test, list(extra), novel, fresh)
            checkpoint["heads"][method] = model.state_dict()
            checkpoint["thresholds"][method] = limit
            outputs[method] = (estimate[h:], nuisance[h:])
    path = folder / f"neutral-{seed}.pt"
    torch.save(checkpoint, path)
    idx = [i for i, k in enumerate(test) if old[k]["condition"] == "both"]
    # Reconstruct a single prediction from the saved weights without any rest field.
    k = names[idx[0]]
    single = [(seed, k)]
    check = torch.load(path, map_location="cpu", weights_only=True)

    def reproject(x):
        return pull.project(x, check["center"].numpy(), check["basis"].numpy())

    full = reproject(pull.observed(fields, inputs, single))
    for method, state in check["heads"].items():
        mode = method if method in CONTEXTS else "upper"
        view = context(isolated, meta, inputs, single, mode, reproject)
        ref, _ = reference(view, check["refs"][mode], constant=method == "offset")
        v = pull.predict(head(state), full - ref)[0]
        expect = result[method]["predictions"][seed][k]["values"]
        if not np.allclose(v, expect, atol=2e-5, rtol=0):
            raise ValueError(f"Replay mismatch {method} {v} vs {expect}")

    # Test counterfactuals become targets only after every prediction has been written.
    actual = paired([(seed, names[i]) for i in idx])
    sel = (np.asarray(idx)[:, None] * 3 + np.arange(3)).ravel()
    observed = z[h:][sel]
    shifts = np.array([old[names[i]]["drift"] for i in idx])
    stats = {
        key: diagnose(actual, observed, est[sel], d[sel], shifts)
        for key, (est, d) in outputs.items()
        if key != "upper_stable"
    }
    stats["mean"] = diagnose(actual, observed, rest.mean(0), torch.zeros(len(sel)), shifts)
    stats["unchanged_rmse"] = float((actual - observed).square().mean().sqrt())
    stats["oracle"] = oracle_control(
        z[:n] - rest, signed, observed - actual, {names[i]: old[names[i]] for i in idx}
    )
    return stats


def permute_held(meta, old):
    """Rotate only scoring targets among identical upstream views."""
    groups = defaultdict(list)
    before = meta["neutral"]
    after = before.copy()
    for key in before:
        if key in old:
            if old[key]["split"] != "test" or old[key]["condition"] != "both":
                raise ValueError("Not a held combined scene")
            groups[meta["upper"][key]].append(key)
    for keys in groups.values():
        for k, q in zip(keys, keys[1:] + keys[:1]):
            after[k] = before[q]
    return meta | {"neutral": after}, sum(v != before[k] for k, v in after.items())


def load_data(root, prior, previous, archive, kind):
    data = read(previous / "design.json")
    challenge = read(previous / "challenge/design.json")
    fresh_data = read(prior / "design.json")
    meta = read(root / "design.json")
    old, extra, fresh = [d["cases"] for d in (data, challenge, fresh_data)]
    validate(fresh_data, old)
    fields = drape.load(previous, archive, kind, data, challenge)
    for folder, info in ((prior, fresh_data), (root, meta)):
        encoded = load_fields(folder, kind, info)
        for key, src in info["replay"].items():
            name = old[src]["upper"] if folder == prior else fresh[src]["upper"]
            if encoded.pop(key).tobytes() != fields[name].tobytes():
                raise ValueError("Native field replay mismatch")
        if fields.keys() & encoded.keys():
            raise ValueError("Duplicate field IDs")
        if folder == prior:
            fields.update(encoded)
    isolated = encoded
    inputs = {
        k: (c["upper"], c["tops"])
        for k, c in (old | fresh | extra).items()
        if c.get("condition") != "visible"
    }
    if (
        set(meta["upper"]) != set(inputs)
        or set(meta["upper"].values()) & set(meta["neutral"].values())
        or set(isolated)
        != set(meta["upper"].values()) | set(meta["neutral"].values()) | {meta["blank"]}
    ):
        raise ValueError("Context and target inventory mismatch")
    return fields, isolated, meta, inputs, old, extra, fresh


def evaluate(root, prior, previous, archive, kind):
    fields, isolated, meta, inputs, old, extra, fresh = load_data(
        root, prior, previous, archive, kind
    )
    prior_results = read(prior / "results.json")["models"][kind]
    result = {
        m: {k: {} for k in ("predictions", "novel", "reversals", "curve_reversals", "thresholds")}
        for m in METHODS
    }
    for m in BASELINES:
        result[m] = prior_results[m]
    stats = dict(leakage=leakage(fields, inputs, extra, meta), rest={})
    swapped, count = permute_held(meta, old)
    if not count:
        raise ValueError("Empty held target control")
    stats["permutation"] = dict(changed=count, forced={})
    probe = {m: {k: {} for k in result[m]} for m in METHODS if m not in BASELINES}
    probe.update({m: result[m] for m in BASELINES})
    with TemporaryDirectory(dir=root) as tmp:
        for seed in (*pull.RUNS, "clean"):

            def run(folder, targets, output):
                return fold(
                    folder,
                    prior / kind,
                    fields,
                    isolated,
                    targets,
                    inputs,
                    old,
                    extra,
                    fresh,
                    seed,
                    output,
                )

            stats["rest"][seed] = run(root / kind, meta, result)
            control = run(Path(tmp), swapped, probe)
            if result != probe or control["oracle"] == stats["rest"][seed]["oracle"]:
                raise ValueError("Unexpected response to held reference swap")
            stats["permutation"]["forced"][seed] = control["oracle"]["forced"]
            print(kind, seed, "checkpoint, prior replay and reference swap passed", flush=True)
    pull.summarize(result, old, extra, fresh)
    return result, stats


def report(root, prior, previous, archive):
    torch.set_num_threads(1)
    lower = lower_bound(read(root / "design.json"), read(previous / "design.json")["cases"])
    data = dict(
        seeds=list(SEEDS),
        sigma=float(SIGMA),
        methods=list(METHODS),
        models={},
        floor=lower,
        diagnostics={},
        sources={p.name: digest(p / "design.json") for p in (root, prior, previous, archive)},
    )
    for kind in ("qwen", "ideo"):
        data["models"][kind], data["diagnostics"][kind] = evaluate(
            root, prior, previous, archive, kind
        )
    save(root / "results.json", data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "previous", "archive"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    report(args.root, args.prior, args.previous, args.archive)
