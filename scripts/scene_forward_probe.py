"""Learn and invert a two-parameter response of frozen, registered VAE fields."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

import scene_hypothesis_probe as h
import scene_neutral_probe as neutral
import scene_pull_probe as pull
from scene_bodice_probe import load_fields, target
from scene_drape_fixtures import pull as signed_pull
from scene_drape_probe import absolute_cutoff
from scene_pivot_trace import SIGMA, digest, read
from scene_print_trio import SEEDS

AXES = dict(drift=list(range(-20, 21, 2)), pull=list(range(-36, 37)))
GRID = torch.cartesian_prod(*(torch.tensor(x).float() for x in AXES.values()))
BASELINES = ("anchored", "offset", "upper", "multi")
METHODS = ("forward", "plain", "uncrossed", "endpoint", "inverse")


def network(width):
    return nn.Sequential(
        nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, width)
    )


def coordinates(x, endpoint):
    # In the null model all parameter pairs with the same edge must agree exactly.
    end = x.sum(dim=1) / 16
    bend = torch.zeros_like(end) if endpoint else x[:, 0] / 10
    return torch.stack((end, bend), 1)


def fit(x, y, endpoint, epochs=260):
    """Predict the entire projected change relative to the same masked frame."""
    torch.manual_seed(720217)
    net = network(y.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    bias = y.mean(0)
    scale = (y - bias).square().mean(0).sqrt().clamp_min(1e-5)
    truth = (y - bias) / scale
    inp = coordinates(x, endpoint)
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        loss = (net(inp) - truth).square().mean()
        loss.backward()
        opt.step()
    if not torch.isfinite(loss):
        raise ValueError("Invalid forward loss")
    return dict(weights=net.state_dict(), scale=scale, bias=bias, endpoint=endpoint)


@torch.no_grad()
def response(model, x):
    net = network(len(model["bias"]))
    net.load_state_dict(model["weights"])
    pred = net.eval()(coordinates(x, model["endpoint"]))
    return pred * model["scale"] + model["bias"]


def metric(model, x, y, *, plain):
    """Discount residual directions that vary across the training scenes."""
    r = ((y - response(model, x)) / model["scale"]).double()
    eye = torch.eye(r.shape[1], dtype=r.dtype)
    cov = r.T @ r / len(r)
    # Stabilize near-duplicates between raw row projections and waist affinities.
    noise = eye * cov.diag().mean().clamp_min(1e-6)
    matrix = noise if plain else 0.95 * cov + 0.05 * noise
    return dict(transform=torch.linalg.inv(torch.linalg.cholesky(matrix)).T, temperature=1.0)


def energy(model, state, obs):
    """One shared bank per fold. Only compare observations to candidate responses."""

    def whiten(y):
        return ((y.double() - model["bias"]) / model["scale"]) @ state["transform"]

    a, b = whiten(obs), whiten(response(model, GRID))
    dist = a.square().sum(1, keepdim=True) + b.square().sum(1)[None, :] - 2 * (a @ b.T)
    if not torch.isfinite(dist).all():
        raise ValueError("Invalid forward distance")
    return dist.clamp_min(0) * 0.5


def log_prior():
    # Broad zero-centered bend prior. No special treatment for zero or signed pull.
    return -0.5 * (GRID[:, 0].double() / 8).square()


def calibrate(model, state, obs, truth):
    """Use even development assignments for scale only, before gate calibration."""
    dist = energy(model, state, obs)
    near = (truth[:, None] - GRID).square().sum(2).argmin(1)
    temps = torch.logspace(-1, 4, 21, dtype=torch.float64)
    losses = torch.stack([nn.functional.cross_entropy(log_prior() - dist / t, near) for t in temps])
    return state | dict(temperature=float(temps[losses.argmin()]))


def estimate(model, state, obs):
    """Marginalize over alternative explanations instead of discarding all but one."""
    mass = torch.softmax(log_prior() - energy(model, state, obs) / state["temperature"], dim=1)
    return (mass @ GRID.double()).numpy(), mass.numpy()


def parameters(rows, cases):
    labels = []
    for _, k in rows:
        c = cases[k]
        p = c["signed"] if "signed" in c else signed_pull(c)
        labels.extend(zip(c["drift"], p, strict=True))
    return torch.tensor(labels, dtype=torch.float32)


def inverse_net(width):
    return nn.Sequential(
        nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2)
    )


def fit_inverse(x, y, stats, epochs=260):
    """Same training views and feature scaling, direct regression of both unknowns."""
    torch.manual_seed(720217)
    net = inverse_net(y.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    inp = (y - stats["bias"]) / stats["scale"]
    target = x / 10
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        loss = (net(inp) - target).square().mean()
        loss.backward()
        opt.step()
    if not torch.isfinite(loss):
        raise ValueError("Invalid inverse loss")
    return net.state_dict()


@torch.no_grad()
def regress(weights, stats, obs):
    net = inverse_net(obs.shape[1])
    net.load_state_dict(weights)
    return (net.eval()((obs - stats["bias"]) / stats["scale"]) * 10).numpy()


def fit_models(x, y, original, dev_x, dev_y):
    models = {}
    for method in ("forward", "uncrossed", "endpoint"):
        n = original if method == "uncrossed" else len(y)
        model = fit(x[:n], y[:n], method == "endpoint")
        for name in (method, "plain") if method == "forward" else (method,):
            state = metric(model, x[:n], y[:n], plain=name == "plain")
            models[name] = model, calibrate(model, state, dev_y, dev_x)
    return models


def projected(fields, top, upper, inputs, rows, pack):
    # The upper field is derived from the current frame before VAE encoding.
    masked = {k: (upper[k], inputs[k][1]) for _, k in rows}
    full = h.encode(pull.registered_rows(fields, inputs, rows), pack)
    base = h.encode(pull.registered_rows(top, masked, rows), pack)
    return full - base


def decode(pack, obs):
    out = {}
    for name, (model, state) in pack["models"].items():
        pairs, mass = estimate(model, state, obs)
        out[name] = pairs.reshape(-1, 3, 2)
        if name == "forward":
            joint = mass.reshape(-1, 3, len(AXES["drift"]), len(AXES["pull"]))
    out["inverse"] = regress(pack["inverse"], pack["models"]["forward"][0], obs).reshape(-1, 3, 2)
    return out, joint


def contrast(model, x, actual):
    """Compare pull-induced changes to hidden zero-pull fields after inference."""
    neutral_x, flipped = x.clone(), x.clone()
    neutral_x[:, 1] = 0
    flipped[:, 1] *= -1
    rest = response(model, neutral_x)
    expected = (response(model, x) - rest) / model["scale"]
    wrong = (response(model, flipped) - rest) / model["scale"]
    measured = actual / model["scale"]
    on = x[:, 1] != 0
    cos = nn.functional.cosine_similarity(measured[on], expected[on], dim=1)

    def ratio(pred):
        return float(
            ((pred[on] - measured[on]).square().sum() / measured[on].square().sum()).sqrt()
        )

    def delta(pred):
        return (pred[on] - measured[on]).square().mean(1)

    return dict(
        n=int(on.sum()),
        cosine=float(cos.mean()),
        relative_rmse=ratio(expected),
        reversed_rmse=ratio(wrong),
        closer=int((delta(expected) < delta(wrong)).sum()),
        beats_zero=int((delta(expected) < delta(torch.zeros_like(expected))).sum()),
    )


def raw_change(model, pack, x, actual, *, reference=None):
    """Lift the 48 linear projections back into two unnormalized rows of VAE vectors."""
    if reference is None:
        reference = x.clone()
        reference[:, 1] = 0
    delta = (response(model, x) - response(model, reference))[:, h.WIDTH :]
    estimate = torch.einsum("nhr,hrc->nhc", delta.reshape(len(x), 2, -1), pack["rows"])
    coeff = torch.einsum("nhc,hrc->nhr", actual, pack["rows"])
    projected = torch.einsum("nhr,hrc->nhc", coeff, pack["rows"])
    on = x[:, 1] != 0
    measured = actual[on]
    norm = measured.square().sum()
    if not norm.isfinite() or norm <= 0:
        raise ValueError("Empty raw delta control")

    def ratio(pred):
        return float(((pred[on] - measured).square().sum() / norm).sqrt())

    return dict(
        n=int(on.sum()),
        relative_rmse=ratio(estimate),
        projection_floor=ratio(projected),
        positive=int(((estimate[on] * measured).flatten(1).sum(1) > 0).sum()),
        cosine=float(
            nn.functional.cosine_similarity(estimate[on].flatten(1), measured.flatten(1)).mean()
        ),
    )


def fixed_edge(pack, fields, inputs, extra, seed):
    """Measure the small change remaining after exact cancellation at the edge."""
    pairs = sorted({c["pair"] for c in extra.values() if c["mode"] == "cancel"})
    if len(pairs) != 12:
        raise ValueError("Expected 12 matched edge interventions")
    params, rows, loc = [], [], []
    for pair in pairs:
        for tag, sign in (("neg", -1), ("pos", 1)):
            k = pair + "-" + tag
            c = extra[k]
            i = c["index"]
            if c["signed"] != 8 * sign or c["drift"][i] != -c["signed"]:
                raise ValueError("Changed fixed-edge intervention")
            params.append((c["drift"][i], c["signed"]))
            loc.append(3 * len(rows) + i)
            rows.append((seed, k))
    bands = h.bands(pull.registered_rows(fields, inputs, rows))[loc]
    measured = bands[1::2] - bands[::2]
    x = torch.tensor(params, dtype=torch.float32)
    stats = {
        name: raw_change(pack["models"][name][0], pack, x[1::2], measured, reference=x[::2])
        for name in ("forward", "uncrossed", "endpoint")
    }
    if stats["endpoint"]["relative_rmse"] != 1.0 or stats["endpoint"]["positive"]:
        raise ValueError("Endpoint-only model distinguished identical inputs")
    return stats


def split_rows(fresh, old, grid, seed):
    fit, cal, test, novel = pull.split(fresh, old, seed)
    other = sorted({s for s, _ in fit})
    crossed = [(s, k) for s in other for k in sorted(grid)]
    dev = [(s, k) for s, k in cal if int(old[k]["pair"].split("-")[-1]) % 2 == 0]
    gates = [(s, k) for s, k in cal if int(old[k]["pair"].split("-")[-1]) % 2]
    if len(dev) != len(gates) or (seed != "clean" and seed in other):
        raise ValueError("Invalid training grid or calibration split")
    return fit, crossed, dev, gates, test, novel


def fold(folder, saved, data, grid, seed, result):
    fields, isolated, meta, inputs, old, extra, fresh = data
    fit, crossed, dev, gates, test, novel = split_rows(fresh, old, grid, seed)
    names = test + list(extra) + novel
    upper = meta["upper"]
    top = {k: isolated[k] for k in set(upper.values())}
    prior = torch.load(saved / f"hypothesis-{seed}.pt", map_location="cpu", weights_only=True)
    pack = {k: prior[k] for k in ("center", "basis", "rows")}
    learn = fit + crossed
    x = parameters(learn, fresh | grid)
    y = projected(fields, top, upper, inputs, learn, pack)
    dev_y = projected(fields, top, upper, inputs, dev, pack)
    pack["models"] = fit_models(x, y, len(fit) * 3, parameters(dev, old), dev_y)
    pack["inverse"] = fit_inverse(x, y, pack["models"]["forward"][0])
    # No held labels, reference fields or neighboring cases enter the joint search.
    unique, restore = h.unique_views(gates + [(seed, k) for k in names], inputs, upper)
    obs = projected(fields, top, upper, inputs, unique, pack)
    predictions, joint = decode(pack, obs)
    labels = [target(old[k]) for _, k in gates]
    pack["thresholds"] = {}
    loc = restore[len(gates) :]
    for name, pairs in predictions.items():
        train = pairs[restore[: len(gates)], :, 1]
        limit = absolute_cutoff(-np.abs(train), labels)
        pack["thresholds"][name] = limit
        values = pairs[loc]
        pull.put(
            result[name],
            seed,
            values[:, :, 1],
            values.sum(2),
            limit,
            test,
            list(extra),
            novel,
            fresh,
        )
    path = folder / f"forward-{seed}.pt"
    torch.save(pack, path)
    check = torch.load(path, map_location="cpu", weights_only=True)
    keys = [k for k in test if old[k]["condition"] == "both"]
    frames = [(seed, k) for k in keys]
    selected = loc[[names.index(k) for k in keys]]
    replay = projected(fields, top, upper, inputs, frames[:1], check)
    single, _ = decode(check, replay)
    for name, values in single.items():
        if not np.allclose(values[0], predictions[name][selected[0]], atol=2e-5, rtol=0):
            raise ValueError(f"Single-frame reload mismatch for {name}")
    ctx, base, full = h.views(fields, top, upper, inputs, frames, prior)
    prev = h.infer(ctx, full - base, prior)[0]["multi"]
    expected = [result["multi"]["predictions"][seed][k]["values"] for k in keys]
    if not np.allclose(prev, expected, atol=2e-5, rtol=0):
        raise ValueError("Prior two-row prediction changed")
    cases = {
        k: dict(mass=joint[i].round(11).tolist(), drift=predictions["forward"][i, :, 0].tolist())
        for k, i in zip(keys, selected, strict=True)
    }
    # Only diagnostics below use the withheld natural state and true parameters.
    truth = parameters(frames, old)
    actual = full - h.paired(isolated, meta["neutral"], inputs, frames, pack)
    stats = {
        m: contrast(model, truth, actual)
        for m, (model, _) in pack["models"].items()
        if m != "plain"
    }
    neutral_rows = {k: (meta["neutral"][k], inputs[k][1]) for _, k in frames}
    measured = h.bands(pull.registered_rows(fields, inputs, frames)) - h.bands(
        pull.registered_rows(isolated, neutral_rows, frames)
    )
    raw = {m: raw_change(pack["models"][m][0], pack, truth, measured) for m in stats}
    return dict(
        cases=cases,
        raw=raw,
        fixed_edge=fixed_edge(pack, fields, inputs, extra, seed),
        contrast=stats,
        temperature={m: state["temperature"] for m, (_, state) in pack["models"].items()},
    )


def augmented(root, previous, prior, drape, archive, kind, info):
    fields, isolated, meta, inputs, old, extra, fresh = neutral.load_data(
        previous, prior, drape, archive, kind
    )
    new = load_fields(root, kind, info)
    for key, src in info["replay"].items():
        if fresh[src]["split"] != "train" or new.pop(key).tobytes() != fields[src].tobytes():
            raise ValueError("Native training replay changed")
    grid = info["cases"]
    if new.keys() != grid.keys() or fields.keys() & new.keys() or inputs.keys() & grid.keys():
        raise ValueError("Crossed field inventory mismatch")
    layouts = {
        (c["cut"], c["background"], c["roll"]): (meta["upper"][k], c["tops"])
        for k, c in fresh.items()
        if c["split"] == "train"
    }
    for k, c in grid.items():
        if (c["top"], c["tops"]) != layouts[(c["cut"], c["background"], c["roll"])]:
            raise ValueError("Training context does not match the archived pose")
        meta["upper"][k] = c["top"]
        inputs[k] = (k, c["tops"])
    fields.update(new)
    return fields, isolated, meta, inputs, old, extra, fresh


def report(root, baseline, previous, prior, drape, archive):
    from scene_forward_fixtures import validate

    torch.set_num_threads(1)
    base = read(baseline / "results.json")
    info = read(root / "design.json")
    validate(info)
    sources = {p.name: digest(p / "design.json") for p in (previous, prior, drape, archive)}
    if base["sources"] != sources or base["sigma"] != float(SIGMA) or base["seeds"] != list(SEEDS):
        raise ValueError("Archived inputs or noise protocol changed")
    out = dict(
        sources=sources,
        crossed=digest(root / "design.json"),
        axes=AXES,
        seeds=list(SEEDS),
        sigma=float(SIGMA),
        methods=[*METHODS, *BASELINES],
        baseline=digest(baseline / "results.json"),
        models={},
        diagnostics={},
    )
    for kind in ("qwen", "ideo"):
        data = augmented(root, previous, prior, drape, archive, kind, info)
        result = {
            m: {
                k: {}
                for k in ("thresholds", "predictions", "reversals", "novel", "curve_reversals")
            }
            for m in METHODS
        }
        result.update({m: base["models"][kind][m] for m in BASELINES})
        folds = {}
        swapped, count = neutral.permute_held(data[2], data[4])
        if not count:
            raise ValueError("Empty held reference swap")
        alternate = (*data[:2], swapped, *data[3:])
        control = {m: {k: {} for k in result[m]} for m in METHODS}
        control.update({m: result[m] for m in BASELINES})
        permutation = dict(changed=count, contrast={})
        with TemporaryDirectory(dir=root) as tmp:
            for seed in (*pull.RUNS, "clean"):

                def run(folder, inputs, scores):
                    return fold(folder, baseline / kind, inputs, info["cases"], seed, scores)

                primary = run(root / kind, data, result)
                check = run(Path(tmp), alternate, control)
                if (
                    result != control
                    or primary["cases"] != check["cases"]
                    or primary["temperature"] != check["temperature"]
                ):
                    raise ValueError("Hidden reference swap changed predictions")
                if primary["contrast"]["forward"] == check["contrast"]["forward"]:
                    raise ValueError("Hidden reference swap did not change scoring targets")
                permutation["contrast"][seed] = check["contrast"]["forward"]
                folds[seed] = primary
                print(
                    kind,
                    seed,
                    "checkpoint, v71 replay and hidden reference swap passed",
                    flush=True,
                )
        pull.summarize(result, *data[-3:])
        out["models"][kind] = result
        out["diagnostics"][kind] = dict(folds=folds, permutation=permutation)
        del data, alternate, swapped
    (root / "results.json").write_text(
        json.dumps(out, allow_nan=False, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "baseline", "previous", "prior", "drape", "archive"):
        cli.add_argument(name, type=Path)
    report(**vars(cli.parse_args()))
