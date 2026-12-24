"""Learn signed pull from matched interventions, then read one frozen VAE frame."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

import scene_drape_probe as drape
from scene_bodice_probe import features, load_fields, target
from scene_drape_fixtures import CONDITIONS, pull
from scene_pivot_trace import SIGMA, digest, read, save
from scene_print_trio import SEEDS
from scene_pull_fixtures import validate

RUNS = tuple(map(str, SEEDS))
NEURAL = ("direct", "pair_only", "anchored")
METHODS = ("previous", "linear", *NEURAL, "stable")
WIDTH = 96
EPOCHS = 160
SCALE = 10.0


def registered_rows(fields, inputs, rows):
    """Sample each frame independently. Inputs carry only field references and anchors."""
    noise, patches = {}, []
    for seed, key in rows:
        name, tops = inputs[key]
        z = fields[name]
        if seed == "clean":
            patches.append(drape.registered(z, tops))
            continue
        if seed not in noise:
            noise[seed] = np.random.default_rng(int(seed)).standard_normal(
                z.shape, dtype=np.float32
            )
        patches.append(drape.registered((1 - SIGMA) * z + SIGMA * noise[seed], tops))
    return np.concatenate(patches)


def observed(fields, inputs, rows):
    return features(registered_rows(fields, inputs, rows))


def split(fresh, old, seed):
    train, test = drape.validate(old)
    if seed not in (*RUNS, "clean"):
        raise ValueError("Unexpected evaluation seed")
    other = ["clean"] if seed == "clean" else [s for s in RUNS if s != seed]
    groups = sorted({c["group"] for c in fresh.values() if c["split"] == "train"})
    fit = [(s, f"{g}-{i}") for s in other for g in groups for i in range(3)]
    cal = [(s, k) for s in other for k in train if old[k]["condition"] != "visible"]
    novel = [k for k, c in fresh.items() if c["split"] == "test"]
    if len(fit) != 144 * len(other) or len(cal) != 240 * len(other) or len(novel) != 84:
        raise ValueError("Unexpected fit/calibration split")
    if any(fresh[k]["split"] != "train" or fresh[k]["group"] != k[:-2] for _, k in fit):
        raise ValueError("Mismatched training triple")
    return fit, cal, test, novel


def projection(x, width=WIDTH):
    """PCA of within-triple changes, fitted before seeing any calibration or test feature."""
    x3 = x.reshape(-1, 3, 3, x.shape[-1])
    delta = (x3 - x3.mean(1, keepdims=True)).reshape(x.shape)
    u, s, _ = np.linalg.svd(delta @ delta.T, hermitian=True)
    if s[width - 1] < 1e-12:
        raise ValueError("Insufficient intervention rank")
    basis = (delta.T @ u[:, :width]) / np.sqrt(s[:width])
    center = x.mean(axis=0)
    # A common scale retains the relative amplitudes of the principal directions.
    scale = np.sqrt(np.mean(((x - center) @ basis) ** 2))
    return center, basis / scale


def objective(pred, signed, method):
    """Rows are [group, view, candidate]. Do not average across separate waists."""
    err = (pred - signed).reshape(-1, 3, 3)
    if method == "direct":
        return err.square().mean()
    # Equivalent to the sum of three squared pairwise difference errors divided by nine.
    relative = (err - err.mean(dim=1, keepdim=True)).square().mean()
    if method == "pair_only":
        return relative
    if method != "anchored":
        raise ValueError("Unexpected training objective")
    zero = signed.reshape_as(err) == 0
    if not torch.all(zero.sum(dim=1) == 1):
        raise ValueError("Each waist needs one observed neutral example per triple")
    return relative + err[zero].square().mean()


def linear_head(x, y):
    """Matched linear null with an unpenalized intercept."""
    a = x.numpy().astype(float)
    b = y.ravel() / SCALE
    center = a.mean(0)
    a -= center
    coef = np.linalg.solve(
        a.T @ a / len(a) + 0.1 * np.eye(a.shape[1]), a.T @ (b - b.mean()) / len(a)
    )
    head = nn.Linear(a.shape[1], 1)
    with torch.no_grad():
        head.weight.copy_(torch.from_numpy(coef[None, :]))
        head.bias.fill_(b.mean() - center @ coef)
    return head.eval()


def network(width):
    return nn.Sequential(
        nn.Linear(width, 96), nn.SiLU(), nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 1)
    )


def invariant_loss(values):
    """Hold the horizontal attachment signal fixed while camera or drape changes."""
    views = values.reshape(-1, 5, 3)
    return (views - views.mean(1, keepdim=True)).square().mean()


def fit_head(x, y, method, epochs=EPOCHS, *, matched=None):
    torch.manual_seed(690217)
    head = network(x.shape[1])
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.003)
    label = torch.as_tensor(y.ravel() / SCALE, dtype=torch.float32)
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = objective(head(x).flatten(), label, method)
        if matched is not None:
            loss = loss + invariant_loss(head(matched))
        loss.backward()
        optimizer.step()
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite training loss")
    return head.eval()


def project(x, center, basis):
    return torch.as_tensor((x - center) @ basis, dtype=torch.float32)


@torch.no_grad()
def predict(head, x):
    return (head(x).reshape(-1, 3) * SCALE).numpy().astype(float)


def select(row, threshold, neutral):
    if not np.isfinite(row).all():
        raise ValueError("Nonfinite estimate")
    j = int(np.argmin(np.abs(row)))
    return dict(
        values=row.tolist(),
        best=j,
        pred=j if abs(row[j]) < threshold else -1,
        neutral=neutral.tolist(),
    )


def replay(path, x, expected):
    """Reload the portable checkpoint and score a single frame free of other views."""
    pack = torch.load(path, map_location="cpu", weights_only=True)
    z = project(x, pack["center"].numpy(), pack["basis"].numpy())
    for method, state in pack["heads"].items():
        head = nn.Linear(z.shape[1], 1) if method == "linear" else network(z.shape[1])
        head.load_state_dict(state)
        if not np.allclose(predict(head.eval(), z), expected[method], atol=2e-5, rtol=1e-5):
            raise ValueError("Single-frame replay failed")


def put(out, seed, values, total, threshold, test, extras, novel, fresh):
    table = {
        k: select(v, threshold, t - v)
        for k, v, t in zip(test + extras + novel, values, total, strict=True)
    }
    out["thresholds"][seed] = threshold
    out["predictions"][seed] = {k: table[k] for k in test}
    out["reversals"][seed] = {k: table[k]["values"] for k in extras}
    out["novel"][seed] = {k: table[k] for k in novel if fresh[k]["mode"] == "curve"}
    out["curve_reversals"][seed] = {
        k: table[k]["values"] for k in novel if fresh[k]["mode"] == "reverse"
    }


def fold(folder, fields, old, challenge, fresh, prior, seed, result):
    fit, cal, test, novel = split(fresh, old, seed)
    extras = list(challenge)
    names = test + extras + novel
    inputs = {k: (c["upper"], c["tops"]) for k, c in (fresh | old | challenge).items()}
    x = observed(fields, inputs, fit)
    center, basis = projection(x)
    train = project(x, center, basis)
    signed = np.array([fresh[k]["signed"] for _, k in fit], dtype=float)
    drift = np.array([fresh[k]["drift"] for _, k in fit], dtype=float)
    heads = {m: fit_head(train, signed, m) for m in NEURAL}
    heads["linear"] = linear_head(train, signed)
    # This separate head measures the visible bend. It never enters the pull estimate or rank.
    heads["total"] = fit_head(train, signed + drift, "direct")
    # Exploratory control. Keep all five views of each older training assignment together.
    # Even IDs measure nuisance variation without labels. Only odd IDs calibrate decisions.
    nuisance_rows = [(s, k) for s, k in cal if int(old[k]["pair"].split("-")[-1]) % 2 == 0]
    nuisance_rows.sort(key=lambda sk: (sk[0], old[sk[1]]["pair"], old[sk[1]]["condition"]))
    cal = [(s, k) for s, k in cal if int(old[k]["pair"].split("-")[-1]) % 2 == 1]
    if len(nuisance_rows) != len(cal):
        raise ValueError("Unbalanced nuisance split")
    for i in range(0, len(nuisance_rows), 5):
        group = nuisance_rows[i : i + 5]
        if len({(s, old[k]["pair"]) for s, k in group}) != 1 or {
            old[k]["condition"] for _, k in group
        } != set(CONDITIONS) - {"late"}:
            raise ValueError("Unmatched nuisance views")
    matched = project(observed(fields, inputs, nuisance_rows), center, basis)
    heads["stable"] = fit_head(train, signed, "anchored", matched=matched)
    calibration = project(observed(fields, inputs, cal), center, basis)
    labels = [target(old[k]) for _, k in cal]
    limits = {
        m: drape.absolute_cutoff(-np.abs(predict(heads[m], calibration)), labels)
        for m in METHODS[1:]
    }
    raw = observed(fields, inputs, [(seed, k) for k in names])
    infer = project(raw, center, basis)
    estimates = {m: predict(head, infer) for m, head in heads.items()}
    for method in METHODS[1:]:
        put(
            result[method],
            seed,
            estimates[method],
            estimates["total"],
            limits[method],
            test,
            extras,
            novel,
            fresh,
        )
    checkpoint = folder / f"pull-{seed}.pt"
    torch.save(
        dict(
            center=torch.from_numpy(center),
            basis=torch.from_numpy(basis),
            heads={m: h.state_dict() for m, h in heads.items()},
            thresholds=limits,
        ),
        checkpoint,
    )
    i = test.index(next(k for k in test if old[k]["condition"] == "both"))
    replay(
        checkpoint,
        observed(fields, inputs, [(seed, names[i])]),
        {m: v[i] for m, v in estimates.items()},
    )
    # Rerun the archived regression so both readouts face the new curve as well.
    _, geom, rev, gates = drape.run_fold(
        fields, old, challenge | {k: fresh[k] for k in novel}, seed
    )
    for mapping, key in ((geom, "estimates"), (rev, "reversals")):
        if any(
            not np.allclose(mapping[k], v, atol=1e-8, rtol=0) for k, v in prior[key][seed].items()
        ):
            raise ValueError("Earlier signed regression changed")
    archived = geom | rev
    vals = np.array([archived[k] for k in names])
    put(
        result["previous"],
        seed,
        vals[:, :, 0] - vals[:, :, 1],
        vals[:, :, 0],
        gates["absolute"],
        test,
        extras,
        novel,
        fresh,
    )


def score(cases, predictions, seeds, keys, *, ambiguous=False):
    rows = [(s, k) for s in seeds for k in keys]
    obs = [cases[k] for _, k in rows]
    pred = [predictions[s][k] for s, k in rows]
    labels = np.array([target(c) for c in obs])
    partial = labels >= 0
    best = np.array([p["best"] for p in pred])
    choice = np.array([p["pred"] for p in pred])
    out = dict(
        forced=int((best == labels).sum()),
        partial=int(partial.sum()),
        exact=int(((choice == labels) & partial).sum()),
        missed=int(((choice < 0) & partial).sum()),
        wrong=int(((choice >= 0) & (choice != labels) & partial).sum()),
        false=int(((choice >= 0) & ~partial).sum()),
        complete=int((~partial).sum()),
    )
    if ambiguous:
        if out["forced"] != 12 * len(seeds):
            raise ValueError("Indistinguishable assignment control failed")
        return out
    actual = np.array([c["signed"] if "signed" in c else pull(c) for c in obs])
    connected = np.array([c["truth"] for c in obs]) >= 0
    drift = np.array([c["drift"] for c in obs])
    values = np.array([p["values"] for p in pred])
    neutral = np.array([p["neutral"] for p in pred])
    out.update(
        mae=float(np.abs(actual - values).mean()),
        zero_mae=float(np.abs(values[~connected]).mean()),
        zero_within_2=int((np.abs(values[~connected]) <= 2).sum()),
        neutral_mae=float(np.abs(neutral - drift).mean()),
        flat_mae=float(np.abs(drift).mean()),
        unchanged_mae=float(np.abs(neutral + values - drift).mean()),
    )
    for label, mask in (
        ("near", connected & (np.abs(actual) <= 4)),
        ("far", connected & (np.abs(actual) > 4)),
        ("all", connected),
    ):
        out[label] = dict(sign=int((actual[mask] * values[mask] > 0).sum()), n=int(mask.sum()))
    return out


def direction(extras, fresh, out, seeds):
    stats = {}
    for mode in ("small", "large", "cancel", "reverse"):
        novel = mode == "reverse"
        cases = fresh if novel else extras
        pairs = sorted(
            {c["group" if novel else "pair"] for c in cases.values() if c["mode"] == mode}
        )
        rev = out["curve_reversals" if novel else "reversals"]
        rows = []
        for seed in seeds:
            for pair in pairs:
                k = pair + "-pos"
                index = cases[k]["index"]
                mag = 8 if novel else cases[k]["signed"]
                a, b = (np.asarray(rev[seed][pair + "-" + tag]) for tag in ("neg", "pos"))
                x, y = a[index], b[index]
                row = [
                    x < y,
                    x < 0 < y,
                    (y - x) / (2 * mag),
                    (abs(x + mag) + abs(y - mag)) / 2,
                    np.abs(np.delete(b - a, index)).mean(),
                    abs((x + y) / 2),
                ]
                if novel:
                    z = rev[seed][pair + "-zero"][index]
                    row.extend(
                        [x < z < y, abs(z), abs(z) < min(abs(x), abs(y)), x < 0 < y and abs(z) <= 2]
                    )
                rows.append(row)
        v = np.array(rows)
        result = dict(
            n=len(v),
            ordered=int(v[:, 0].sum()),
            both_signs=int(v[:, 1].sum()),
            median_gain=float(np.median(v[:, 2])),
            mae=float(v[:, 3].mean()),
            spill=float(v[:, 4].mean()),
            midpoint_bias=float(v[:, 5].mean()),
        )
        if novel:
            result.update(
                monotonic=int(v[:, 6].sum()),
                zero_mae=float(v[:, 7].mean()),
                closest=int(v[:, 8].sum()),
                both_and_neutral=int(v[:, 9].sum()),
            )
        stats[mode] = result
    return stats


def nuisance(old, out, seeds):
    """Matched label-preserving interventions, changing only one nuisance per comparison."""
    changes = {}
    for label, a, b in (
        ("drape", "roll", "both"),
        ("camera", "independent", "both"),
        ("profile", "both", "curve"),
    ):
        diffs = []
        for seed in seeds:
            pred = out["predictions"][seed]
            for k, c in old.items():
                if c["split"] != "test" or c["condition"] != a:
                    continue
                q = out["novel"][seed]["curve-" + k] if b == "curve" else pred[c["pair"] + "-" + b]
                diffs.extend(np.abs(np.subtract(pred[k]["values"], q["values"])))
        changes[label] = float(np.mean(diffs))
    return changes


def summarize(result, old, challenge, fresh):
    for m, out in result.items():
        out["metrics"], out["direction"] = {}, {}
        for label, seeds in [(s, [s]) for s in (*RUNS, "clean")] + [("noisy", RUNS)]:
            metrics = {}
            for cond in CONDITIONS:
                keys = [
                    k for k, c in old.items() if c["split"] == "test" and c["condition"] == cond
                ]
                metrics[cond] = score(
                    old, out["predictions"], seeds, keys, ambiguous=cond == "late"
                )
            metrics["curve"] = score(fresh, out["novel"], seeds, list(out["novel"][seeds[0]]))
            metrics["nuisance"] = nuisance(old, out, seeds)
            out["metrics"][label] = metrics
            out["direction"][label] = direction(challenge, fresh, out, seeds)
        print(
            m,
            "both",
            out["metrics"]["noisy"]["both"],
            "fixed edge",
            out["direction"]["noisy"]["cancel"],
            flush=True,
        )


def evaluate(root, previous, archive, kind):
    info = read(previous / "design.json")
    old = info["cases"]
    challenge = read(previous / "challenge/design.json")
    prior = read(previous / "results.json")["models"][kind]
    meta = read(root / "design.json")
    validate(meta, old)
    fields = drape.load(previous, archive, kind, info, challenge)
    new = load_fields(root, kind, meta)
    for key, src in meta["replay"].items():
        name = old[src]["upper"]
        if (
            meta["images"][key] != digest(previous / "frames" / (name + ".png"))
            or new.pop(key).tobytes() != fields[name].tobytes()
        ):
            raise ValueError("Archived native field mismatch")
    if fields.keys() & new.keys():
        raise ValueError("Overlapping field IDs")
    fields.update(new)
    result = {
        m: {k: {} for k in ("predictions", "novel", "reversals", "curve_reversals", "thresholds")}
        for m in METHODS
    }
    for seed in (*RUNS, "clean"):
        fold(root / kind, fields, old, challenge["cases"], meta["cases"], prior, seed, result)
        print(kind, seed, "checkpoint and archived predictions verified", flush=True)
    summarize(result, old, challenge["cases"], meta["cases"])
    return result


def report(root, previous, archive):
    torch.set_num_threads(1)
    data = dict(seeds=list(SEEDS), sigma=float(SIGMA), methods=list(METHODS), models={})
    for kind in ("qwen", "ideo"):
        data["models"][kind] = evaluate(root, previous, archive, kind)
    save(root / "results.json", data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("previous", type=Path)
    cli.add_argument("archive", type=Path)
    args = cli.parse_args()
    report(args.root, args.previous, args.archive)
