"""Choose a zero-pull reference by comparing two rows of a single frozen VAE view."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

import scene_neutral_probe as neutral
import scene_pull_probe as pull
from scene_bodice_probe import features, target
from scene_drape_fixtures import pull as signed_pull
from scene_drape_probe import absolute_cutoff
from scene_pivot_trace import SIGMA, digest, read, save
from scene_print_trio import SEEDS

LEVELS = torch.arange(-20, 21, 4, dtype=torch.float32)
BANDS = {"high": [0], "low": [1], "multi": [0, 1]}
BASELINES = ("anchored", "offset", "upper")
METHODS = (*BANDS, "fixed", "reverse_bank", "transfer")
WIDTH = pull.WIDTH
RANK = 24


def bands(patches):
    """Sample waist +8 and +24 px in the camera-corrected 4 x 6 window."""
    return torch.from_numpy(patches).float().reshape(len(patches), 4, 6, -1)[:, 2:].flatten(2)


def fit_bands(x):
    # Only intervention variation in the training triples defines the two row bases.
    views = x.reshape(-1, 3, 3, 2, x.shape[-1])
    centered = (views - views.mean(1, keepdim=True)).reshape_as(x)
    _, s, vh = torch.linalg.svd(centered.transpose(0, 1), full_matrices=False)
    if (s[:, RANK - 1] < 1e-6).any():
        raise ValueError("Insufficient height variation")
    return vh[:, :RANK].contiguous()


def encode(raw, pack):
    waist = pull.project(features(raw), pack["center"].numpy(), pack["basis"].numpy())
    local = torch.einsum("nhc,hrc->nhr", bands(raw), pack["rows"])
    return torch.cat([waist, local.flatten(1)], dim=1)


def network(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 128), nn.SiLU(), nn.Linear(128, outputs))


def condition(coeff, drift):
    """The upstream view fixes a continuous family of rest states before selection."""
    d = drift / pull.SCALE
    basis = torch.stack([torch.ones_like(d), d, d.square() / (1 + d.square())], dim=-1)
    return (coeff[:, None, :, :] * basis[..., None]).sum(2)


def fit_bank(ctx, target_delta, drift, epochs=160):
    torch.manual_seed(710217)
    net = network(ctx.shape[1], target_delta.shape[1] * 3)
    optim = torch.optim.AdamW(net.parameters(), lr=0.003)
    bias = target_delta.mean(0)
    parts = (target_delta - bias).split([WIDTH, RANK, RANK], dim=1)
    scale = torch.cat([v.square().mean().sqrt().clamp_min(1e-5).expand(v.shape[1]) for v in parts])
    x0 = ctx.mean(0)
    xscale = (ctx - x0).square().mean().sqrt().clamp_min(1e-5)
    x = (ctx - x0) / xscale
    y = (target_delta - bias) / scale
    for _ in range(epochs):
        optim.zero_grad(set_to_none=True)
        coeff = net(x).reshape(len(x), 3, -1)
        loss = (condition(coeff, drift[:, None])[:, 0] - y).square().mean()
        loss.backward()
        optim.step()
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite reference loss")
    return dict(x0=x0, xscale=xscale, bias=bias, scale=scale, weights=net.state_dict())


@torch.no_grad()
def propose(ctx, bank, levels):
    net = network(ctx.shape[1], len(bank["bias"]) * 3)
    net.load_state_dict(bank["weights"])
    coeff = net.eval()((ctx - bank["x0"]) / bank["xscale"]).reshape(len(ctx), 3, -1)
    return condition(coeff, levels) * bank["scale"] + bank["bias"]


def row_errors(residual, indices):
    return residual[:, :, WIDTH:].unflatten(2, (2, RANK))[:, :, indices].flatten(2)


def scorer(width):
    return nn.Sequential(nn.Linear(width, 48), nn.SiLU(), nn.Linear(48, 1))


def fit_selector(errors, drift, levels, epochs=100):
    """A candidate-independent scorer sees only observed minus proposed row features."""
    torch.manual_seed(710218)
    net = scorer(errors.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    sigma = errors.square().mean((0, 1)).sqrt().clamp_min(1e-5)
    x = errors / sigma
    y = (drift[:, None] - levels) / pull.SCALE
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        distance = net(x).squeeze(-1)
        loss = (distance - y).square().mean()
        loss.backward()
        opt.step()
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite selector loss")
    return dict(weights=net.state_dict(), sigma=sigma)


@torch.no_grad()
def choose(residual, pack):
    picks = {}
    for mode, indices in (BANDS | {"transfer": BANDS["multi"]}).items():
        x = row_errors(residual, indices)
        state = pack["selectors"][mode]
        net = scorer(x.shape[-1])
        net.load_state_dict(state["weights"])
        scores = net.eval()(x / state["sigma"]).squeeze(-1).abs()
        if not torch.isfinite(scores).all():
            raise ValueError("Invalid candidate score")
        picks[mode] = scores.argmin(1)
    picks["fixed"] = torch.full_like(picks["multi"], len(pack["levels"]) // 2)
    picks["reverse_bank"] = len(pack["levels"]) - 1 - picks["multi"]
    return picks


def take(tensor, idx):
    return tensor[torch.arange(len(idx)), idx]


def views(fields, isolated, upper, inputs, rows, pack):
    def project(x):
        return pull.project(x, pack["center"].numpy(), pack["basis"].numpy())

    masked = {k: (upper[k], inputs[k][1]) for _, k in rows}
    ctx = neutral.context(isolated, {"upper": upper}, inputs, rows, "upper", project)
    start = encode(pull.registered_rows(isolated, masked, rows), pack)
    full = encode(pull.registered_rows(fields, inputs, rows), pack)
    return ctx, start, full


def infer(ctx, observed_delta, pack):
    bank = propose(ctx, pack["bank"], pack["levels"])
    residual = observed_delta[:, None] - bank
    picks = choose(residual, pack)
    head = neutral.head(pack["head"])
    values = {k: pull.predict(head, take(residual[:, :, :WIDTH], i)) for k, i in picks.items()}
    return values, picks, bank


def latent_error(bank, rest):
    return (bank[:, :, :WIDTH] - rest[:, None, :WIDTH]).square().mean(2)


def transfer_examples(ctx, observed, rest, drift, cuts):
    """Train the selector on the bank's errors on cuts excluded from fitting that bank."""
    if len(cuts) != len(ctx) or len(set(cuts)) != 2:
        raise ValueError("Expected two training cuts")
    proposals = torch.empty((len(ctx), len(LEVELS), rest.shape[1]))
    for cut in sorted(set(cuts)):
        hold = torch.tensor([k == cut for k in cuts])
        bank = fit_bank(ctx[~hold], rest[~hold], drift[~hold])
        proposals[hold] = propose(ctx[hold], bank, LEVELS)
    winner = latent_error(proposals, rest).argmin(1)
    return row_errors(observed[:, None] - proposals, BANDS["multi"]), LEVELS[winner]


def fit_models(ctx, observed_delta, rest_delta, drift, signed, cuts):
    bank = fit_bank(ctx, rest_delta, drift)
    residual = observed_delta[:, None] - propose(ctx, bank, LEVELS)
    selectors = {
        m: fit_selector(row_errors(residual, indices), drift, LEVELS)
        for m, indices in BANDS.items()
    }
    errors, best = transfer_examples(ctx, observed_delta, rest_delta, drift, cuts)
    selectors["transfer"] = fit_selector(errors, best, LEVELS)
    # Use the same readout for every ablation. Only training gets continuous bend labels.
    ref = propose(ctx, bank, drift[:, None])[:, 0]
    head = pull.fit_head((observed_delta - ref)[:, :WIDTH], signed, "anchored")
    return dict(bank=bank, selectors=selectors, head=head.state_dict(), levels=LEVELS)


def paired(isolated, mapping, inputs, rows, pack):
    targets = {k: (mapping[k], inputs[k][1]) for _, k in rows}
    return encode(pull.registered_rows(isolated, targets, rows), pack)


def diagnostics(cases, bank, picks, observed, rest, pack):
    """Test labels enter only after the one-frame decisions and thresholds are frozen."""
    shifts = torch.tensor([c["drift"] for c in cases.values()]).flatten()
    truth = np.stack([signed_pull(c) for c in cases.values()])
    active = np.asarray([c["truth"] for c in cases.values()]) >= 0
    labels = np.array([target(c) for c in cases.values()])
    mse = latent_error(bank, rest)
    head = neutral.head(pack["head"])
    metrics = {}
    for method, idx in (picks | {"min_error": mse.argmin(1)}).items():
        drift = pack["levels"][idx]
        values = pull.predict(head, (observed - take(bank, idx))[:, :WIDTH])
        metrics[method] = dict(
            drift_mae=float((drift - shifts).abs().mean()),
            rmse=float(take(mse, idx).mean().sqrt()),
            histogram=torch.bincount(idx, minlength=len(pack["levels"])).tolist(),
            sign=int((values * truth > 0)[active].sum()),
            forced=int((np.abs(values).argmin(1) == labels).sum()),
        )
    return metrics


def unique_views(rows, inputs, upper):
    """Evaluate identical field/pose/grid triples once, independent of assignment labels."""
    lookup, unique, restore = {}, [], []
    for seed, k in rows:
        frame, tops = inputs[k]
        view = seed, frame, upper[k], tuple(map(tuple, tops))
        if view not in lookup:
            lookup[view] = len(unique)
            unique.append((seed, k))
        restore.append(lookup[view])
    return unique, np.asarray(restore)


def fold(folder, prior, data, seed, result):
    fields, isolated, meta, inputs, old, extra, fresh = data
    fit, cal, test, novel = pull.split(fresh, old, seed)
    cal = [(s, k) for s, k in cal if int(old[k]["pair"].split("-")[-1]) % 2]
    names = test + list(extra) + novel
    unique, restore = unique_views(cal + [(seed, k) for k in names], inputs, meta["upper"])
    rows = fit + unique
    n = len(fit) * 3
    saved = torch.load(prior / f"pull-{seed}.pt", map_location="cpu", weights_only=True)
    pack = {k: saved[k] for k in ("center", "basis")}
    pack["rows"] = fit_bands(bands(pull.registered_rows(fields, inputs, fit)))
    # Restrict the model to observations and tops. No paired images in this inventory.
    top = {v: isolated[v] for v in set(meta["upper"].values())}
    ctx, start, full = views(fields, top, meta["upper"], inputs, rows, pack)
    delta = full - start
    train_targets = {k: meta["neutral"][k] for _, k in fit}
    rest = paired(isolated, train_targets, inputs, fit, pack)
    signed = np.array([fresh[k]["signed"] for _, k in fit])
    drift = torch.tensor([fresh[k]["drift"] for _, k in fit], dtype=torch.float32).flatten()
    cuts = [fresh[k]["cut"] for _, k in fit for _ in range(3)]
    pack.update(fit_models(ctx[:n], delta[:n], rest - start[:n], drift, signed, cuts))
    values, picks, bank = infer(ctx[n:], delta[n:], pack)
    test_rows = restore[len(cal) :]
    total = pull.predict(neutral.head(saved["heads"]["total"]), full[n:, :WIDTH])[test_rows]
    anchor = pull.predict(neutral.head(saved["heads"]["anchored"]), full[n:, :WIDTH])[test_rows]
    neutral.replay_prior(result["anchored"], seed, names, anchor, saved["thresholds"]["anchored"])
    labels = [target(old[k]) for _, k in cal]
    pack["thresholds"] = {}
    for method, v in values.items():
        v = v[restore]
        limit = absolute_cutoff(-np.abs(v[: len(cal)]), labels)
        pack["thresholds"][method] = limit
        pull.put(result[method], seed, v[len(cal) :], total, limit, test, list(extra), novel, fresh)
    path = folder / f"hypothesis-{seed}.pt"
    torch.save(pack, path)
    check = torch.load(path, map_location="cpu", weights_only=True)
    keys = [k for k in test if old[k]["condition"] == "both"]
    frames = [(seed, k) for k in keys]
    positions = np.array([names.index(k) for k in keys])
    local = (test_rows[positions, None] * 3 + np.arange(3)).ravel()
    winners = {m: i[local] for m, i in picks.items()}

    def selection(method):
        shifts = pack["levels"][winners[method]].view(-1, 3).tolist()
        return dict(zip(keys, shifts, strict=True))

    # Replay from one full field and its masked version, without any other case or target.
    k = keys[0]
    view, base, observed = views(fields, top, meta["upper"], inputs, frames[:1], check)
    replay, indices, _ = infer(view, observed - base, check)
    for m in METHODS:
        if not torch.equal(indices[m], winners[m][:3]) or not np.allclose(
            replay[m][0], result[m]["predictions"][seed][k]["values"], rtol=0, atol=2e-5
        ):
            raise ValueError(f"One-frame replay mismatch: {m}")
    cases = {k: old[k] for k in keys}
    actual = paired(isolated, meta["neutral"], inputs, frames, pack)
    stats = diagnostics(
        cases, bank[local], winners, delta[local + n], actual - start[local + n], pack
    )
    return dict(
        selection=selection("multi"), transfer_selection=selection("transfer"), scores=stats
    )


def run_folds(folder, prior, data, result):
    fields, isolated, meta, inputs, old, extra, fresh = data
    swapped, count = neutral.permute_held(meta, old)
    altered = fields, isolated, swapped, inputs, old, extra, fresh
    control = {m: {k: {} for k in result[m]} for m in METHODS}
    control.update({m: result[m] for m in BASELINES})
    folds = {}
    with TemporaryDirectory(dir=folder) as tmp:
        for seed in (*pull.RUNS, "clean"):
            original = fold(folder, prior, data, seed, result)
            replay = fold(Path(tmp), prior, altered, seed, control)
            if result != control or any(
                original[k] != replay[k] for k in ("selection", "transfer_selection")
            ):
                raise ValueError("Permuted held references changed single-view decisions")
            if not count or original["scores"]["min_error"] == replay["scores"]["min_error"]:
                raise ValueError("Missing positive control for held reference swap")
            folds[seed] = original | dict(swapped=count, permuted=replay["scores"]["min_error"])
            print(folder.name, seed, original["scores"]["multi"], flush=True)
    return folds


def distribution_gap(folder, data, folds):
    """Replay the same selector across grid changes and progressively less familiar scenes."""
    fields, isolated, meta, inputs, old, _, fresh = data
    top = {v: isolated[v] for v in set(meta["upper"].values())}
    report = {}
    for seed in pull.RUNS:
        pack = torch.load(folder / f"hypothesis-{seed}.pt", map_location="cpu", weights_only=True)
        fit, _, test, _ = pull.split(fresh, old, seed)
        training = sorted({k for _, k in fit})
        known = [k for k, c in old.items() if c["split"] == "train" and c["condition"] == "both"]
        unknown = [k for k in test if old[k]["condition"] == "both"]
        report[seed] = {}
        for name, rows, cases in (
            ("seen", fit, fresh),
            ("grid", [(seed, k) for k in training], fresh),
            ("train_layout", [(seed, k) for k in known], old),
            ("test_layout", [(seed, k) for k in unknown], old),
        ):
            ctx, base, full = views(fields, top, meta["upper"], inputs, rows, pack)
            _, picks, _ = infer(ctx, full - base, pack)
            drift = np.array([cases[k]["drift"] for _, k in rows]).flatten()
            stats = {}
            for m in ("multi", "transfer", "fixed"):
                chosen = pack["levels"][picks[m]].numpy()
                if name == "test_layout" and m != "fixed":
                    key = "selection" if m == "multi" else "transfer_selection"
                    expected = np.array([folds[seed][key][k] for k in unknown]).flatten()
                    if not np.array_equal(chosen, expected):
                        raise ValueError("Batch-dependent drape selection")
                stats[m] = dict(
                    n=len(drift),
                    mae=float(np.abs(chosen - drift).mean()),
                    bias=float((chosen - drift).mean()),
                    extreme=int((np.abs(chosen) == 20).sum()),
                )
            report[seed][name] = stats
    return report


def report(root, previous, prior, drape, archive):
    torch.set_num_threads(1)
    root.mkdir(parents=True, exist_ok=True)
    baseline = read(previous / "results.json")
    sources = {p.name: digest(p / "design.json") for p in (previous, prior, drape, archive)}
    if (
        baseline["sources"] != sources
        or baseline["seeds"] != list(SEEDS)
        or baseline["sigma"] != float(SIGMA)
    ):
        raise ValueError("Unmatched archives or grids")
    out = dict(
        seeds=list(SEEDS),
        sigma=float(SIGMA),
        levels=LEVELS.tolist(),
        methods=[*METHODS, *BASELINES],
        models={},
        diagnostics={},
        sources=sources,
        baseline=digest(previous / "results.json"),
    )
    for kind in ("qwen", "ideo"):
        data = neutral.load_data(previous, prior, drape, archive, kind)
        old, extra, fresh = data[-3:]
        folder = root / kind
        folder.mkdir(exist_ok=True)
        result = {
            m: {
                k: {}
                for k in ("predictions", "novel", "reversals", "curve_reversals", "thresholds")
            }
            for m in METHODS
        }
        result.update({m: baseline["models"][kind][m] for m in BASELINES})
        folds = run_folds(folder, prior / kind, data, result)
        pull.summarize(result, old, extra, fresh)
        out["models"][kind] = result
        out["diagnostics"][kind] = dict(folds=folds, shift=distribution_gap(folder, data, folds))
    save(root / "results.json", out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "previous", "prior", "drape", "archive"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    report(args.root, args.previous, args.prior, args.drape, args.archive)
