"""Distill Q3 part localization into an offline probe on clean Qwen VAE tokens."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from qwen_image21_scene_pivot_query import standardize
from qwen_image21_scene_search import (
    PARTS,
    arm_scale,
    condition,
    fixtures,
    linear,
    load,
    log_rows,
    mirror_consistency,
    paired,
    peak,
    summarize,
    targets,
    train_labels,
    validate,
)

# Fixed before scoring. The first seed is exported, with no validation selection.
SEEDS = (17, 29, 43, 61, 83)
METHODS = ("labels7", "labels", "maps", "features", "shuffled")
PRIMARY = "features"
SHIFTS = ((0, 0), (-13, -7), (7, -13), (13, 7), (-7, 13))


def variants(train):
    # Translate in 256 px input space, then optionally reflect the result.
    for index, (dx, dy) in enumerate(SHIFTS):
        for flip in (False, True):
            for j, ident in enumerate(train):
                yield dict(
                    id=f"{ident}_s{index}" + ("_flip" if flip else ""),
                    source=ident,
                    dx=dx,
                    dy=dy,
                    mirror=flip,
                    noise_number=index * len(train) + j,
                )


def label(row, v):
    result = {}
    for p, coords in targets(row, False).items():
        xy = np.asarray(coords) + np.array([v["dx"], v["dy"]]) * 0.75
        if v["mirror"]:
            xy[:, 0] = 191 - xy[:, 0]
        if not ((0 <= xy) & (xy <= 191)).all():
            raise ValueError("augmentation moved a landmark off frame")
        result[p] = xy.tolist()
    return result


def prepare(prior, root):
    from PIL import Image

    subjects, train, test = fixtures()
    validate(prior, train, test)
    folder = root / "augmented"
    folder.mkdir()
    records = list(variants(train))
    for v in records:
        label(subjects[v["source"]], v)
        path = folder / (v["id"].removesuffix("_flip") + ".png")
        v["pose"] = str(path.resolve())
        if v["mirror"]:
            continue
        src = prior / "frames" / (v["source"] + ".png")
        if v["dx"] == v["dy"] == 0:
            shutil.copyfile(src, path)
            continue
        with Image.open(src) as img:
            if img.size != (256, 256):
                raise ValueError("expected 256px PNG")
            im = np.asarray(img.convert("RGBA"))
        pad = max(abs(v["dx"]), abs(v["dy"]))
        extended = np.pad(im, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
        x, y = pad - v["dx"], pad - v["dy"]
        Image.fromarray(extended[y : y + 256, x : x + 256]).save(path)
    (root / "training.json").write_text(json.dumps(records, indent=2) + "\n")


def validate_training(prior, root, train):
    expected = list(variants(train))
    for v in expected:
        v["pose"] = str(
            (root / "augmented" / (v["id"].removesuffix("_flip") + ".png")).resolve()
        )
    if json.loads((root / "training.json").read_text()) != expected:
        raise ValueError("wrong source, transform or partition")
    observed = log_rows(root / "training.log")
    if [(r["id"], r["noise_number"], r["layer"], r["isolated"]) for r in observed] != [
        (v["id"], v["noise_number"], 3, False) for v in expected
    ]:
        raise ValueError("wrong Q3 training capture")
    for v in expected[: len(train)]:
        for folder, suffix in (("vae", ".latent.f32"), ("taps", ".layer3.q.f32")):
            orig = (prior / folder / (v["source"] + suffix)).read_bytes()
            if (root / "taps" / (v["id"] + suffix)).read_bytes() != orig:
                raise ValueError("untransformed sample differs from reference")
    return expected


def read_arrays(folder, ids, suffix, channels):
    arrays = []
    for ident in ids:
        path = folder / (ident + suffix)
        if path.stat().st_size != 256 * channels * 4:
            raise ValueError(f"bad size {path}")
        a = np.fromfile(path, "<f4").reshape(256, channels)
        if not np.isfinite(a).all():
            raise ValueError(f"nonfinite {path}")
        arrays.append(a)
    return np.stack(arrays)


def teacher_features(q, n, count=32):
    """Fit a spatially centered PCA basis on the original training views only."""
    x = q - q.mean(1, keepdims=True)
    base = x[:n].reshape(-1, q.shape[-1])
    values, u = np.linalg.eigh(base @ base.T)
    values, u = values[-count:], u[:, -count:]
    if not np.isfinite(values).all() or values.min() < 1e-6:
        raise ValueError("degenerate training PCA")
    # Canonical signs avoid changing the auxiliary targets on an SVD sign flip.
    u *= np.sign(u[np.argmax(abs(u), axis=0), np.arange(count)])
    basis = (base.T @ u) * (np.sqrt(np.float32(len(base))) / values)
    return x @ basis


def model_and_aux():
    from torch import nn

    return nn.ModuleList(
        [
            nn.Conv2d(64, 32, 1),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.Conv2d(32, 4, 1),
        ]
    ), nn.Conv2d(32, 32, 1)


def forward(model, latent):
    from torch.nn import functional as F

    x = F.normalize(latent, dim=2, eps=1e-8) * 8
    x = x.transpose(1, 2).reshape(-1, 64, 16, 16)
    h = F.relu(model[0](x))
    for i in (1, 2):
        h = F.relu(h + model[i](h))
    return model[3](h).flatten(2), h


def export(model, path):
    with path.open("xb") as stream:
        stream.write(b"Q3S1")
        for tensor in model.parameters():
            a = tensor.detach().cpu().numpy().astype("<f4")
            if not np.isfinite(a).all():
                raise ValueError("nonfinite weight")
            stream.write(a.tobytes())


def train_one(seed, name, z, truth, soft, features, n, steps=180):
    import torch
    from torch.nn import functional as F

    torch.manual_seed(seed)
    model, aux = model_and_aux()
    optimizer = torch.optim.AdamW([*model.parameters(), *aux.parameters()], lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=0.0003
    )
    goal = truth if name in ("labels7", "labels") else (truth + soft) / 2
    if name == "shuffled":
        # Destroy correspondence within each view without changing the map loss or SGD stream.
        order = np.random.default_rng(seed).random((len(z), 256)).argsort(1)
        features = features[torch.arange(len(z))[:, None], torch.from_numpy(order)]
    for _ in range(steps):
        ids = torch.randint(len(z), (14,))
        if name == "labels7":
            ids = ids % n
        y, h = forward(model, z[ids])
        loss = F.mse_loss(y, goal[ids])
        if name in ("features", "shuffled"):
            loss = loss + 0.35 * F.mse_loss(
                aux(h).flatten(2).transpose(1, 2), features[ids]
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
    return model.eval()


def train_all(prior, root):
    import torch

    subjects, train, test = fixtures()
    validate(prior, train, test)
    records = validate_training(prior, root, train)
    ids = [v["id"] for v in records]
    labels = train_labels([label(subjects[v["source"]], v) for v in records])
    n = len(train)
    q = load(root, ids, 3, "q")
    # Refit the teacher on the seven unchanged frames. No held-out tap is needed.
    linear(q[:n], labels[:n], root / "teacher.f32")
    w = np.fromfile(root / "teacher.f32", "<f4").reshape(4096, 4)
    ref = np.fromfile(prior / "q3.f32", "<f4").reshape(4096, 4)
    if not np.allclose(w, ref, atol=1e-7, rtol=1e-5):
        raise ValueError("training probe differs from Q3")
    soft = torch.from_numpy(standardize((q @ w).transpose(0, 2, 1)))
    features = torch.from_numpy(teacher_features(q, n))
    del q
    truth = torch.from_numpy(standardize(labels.transpose(0, 2, 1)))
    z = torch.from_numpy(read_arrays(root / "taps", ids, ".latent.f32", 64))
    models = {}
    for seed in SEEDS:
        models[seed] = {}
        for name in METHODS:
            model = train_one(seed, name, z, truth, soft, features, n)
            models[seed][name] = model
            if seed == SEEDS[0]:
                export(model, root / f"{name}.q3s")
            print("trained", seed, name, flush=True)
    return models


def metrics(rows):
    return dict(
        summary=summarize(rows),
        paired=paired(rows),
        mirror_consistency=mirror_consistency(rows),
    )


def score(subjects, keys, maps, scale):
    for name, values in list(maps.items()):
        if name != "prior":
            maps["linked_" + name] = np.stack([condition(a, *scale) for a in values])
    rows = []
    for j, key in enumerate(keys):
        ident = key.removesuffix("_flip")
        flip = key != ident
        pred = {
            p: {k: peak(m[j, b]).tolist() for k, m in maps.items()}
            for b, p in enumerate(PARTS)
        }
        rows.append(
            dict(id=ident, flip=flip, pred=pred, targets=targets(subjects[ident], flip))
        )
    return dict(
        rows=rows,
        **metrics(rows),
        cross_clip=metrics([r for r in rows if r["id"].startswith("ninja22_")]),
    )


def run(prior, root):
    import torch

    torch.set_num_threads(2)
    models = train_all(prior, root)
    subjects, train, test = fixtures()
    ids = validate(prior, train, test)
    n = len(train)
    training = [targets(subjects[i], False) for i in train]
    labels = train_labels(training)
    latent = read_arrays(prior / "vae", ids, ".latent.f32", 64)
    x = latent / np.maximum(np.linalg.norm(latent, axis=-1, keepdims=True), 1e-8)
    w = np.fromfile(root / "teacher.f32", "<f4").reshape(4096, 4)
    fixed = dict(
        vae=standardize(linear(x, labels)),
        q3=standardize((load(prior, ids[n:], 3, "q") @ w).transpose(0, 2, 1)),
        prior=np.broadcast_to(standardize(labels.mean(0).T), (len(ids) - n, 4, 256)),
    )
    replays = {}
    for seed, group in models.items():
        maps = fixed.copy()
        with torch.inference_mode():
            for name, model in group.items():
                out = forward(model, torch.from_numpy(latent))[0].numpy()
                if seed == SEEDS[0] and name == PRIMARY:
                    np.save(root / "expected.npy", out.transpose(0, 2, 1))
                maps[name] = standardize(out[n:])
        result = score(subjects, ids[n:], maps, arm_scale(training))
        if seed == SEEDS[0]:
            result["student"] = dict(
                primary=PRIMARY, seed=seed, views=len(train) * 2 * len(SHIFTS)
            )
            (root / "search.json").write_text(
                json.dumps(result, allow_nan=False, indent=2) + "\n"
            )
        del result["rows"]
        replays[seed] = result
        print(
            seed,
            {
                k: (
                    result["summary"]["palm"][k]["normal"]["hits"],
                    result["paired"][k]["normal"],
                )
                for k in fixed.keys() | set(METHODS)
            },
            flush=True,
        )
    (root / "seeds.json").write_text(
        json.dumps(replays, allow_nan=False, indent=2) + "\n"
    )
    (root / "frames").mkdir()
    for i in test:
        shutil.copyfile(prior / "frames" / (i + ".png"), root / "frames" / (i + ".png"))


def timing(rows, key):
    values = np.asarray([row[key] for row in rows])
    if not np.isfinite(values).all() or values.min() <= 0:
        raise ValueError("bad timing")
    return float(np.median(values))


def check_points(got, expected, test_rows):
    got = np.asarray(got)
    if got.shape != expected.shape or not np.allclose(
        got, expected, atol=0.001, rtol=0
    ):
        raise ValueError("student coordinate mismatch")
    for actual, reference, row in zip(
        got[-len(test_rows) :], expected[-len(test_rows) :], test_rows
    ):
        for xy, ref, p in zip(actual, reference, PARTS):
            truth = np.asarray(row["targets"][p])
            if not np.array_equal(
                np.linalg.norm(truth - xy, axis=1) <= 12,
                np.linalg.norm(truth - ref, axis=1) <= 12,
            ):
                raise ValueError("student hit changed")
    return float(abs(got - expected).max())


def verify(prior, root):
    from qwen_image21_scene_search import verify_native

    _, train, test = fixtures()
    ids = validate(prior, train, test)
    rows = json.loads((root / "search.json").read_text())["rows"]
    if [r["id"] + ("_flip" if r["flip"] else "") for r in rows] != ids[len(train) :]:
        raise ValueError("incomplete held-out set")
    native = log_rows(root / "native.log")
    encoded = log_rows(root / "encode.log")
    for observed in (native, encoded):
        if [r["id"] for r in observed] != ids:
            raise ValueError("wrong native frames")
    if not all(r["parity_checked"] for r in encoded):
        raise ValueError("missing latent parity check")
    raw = read_arrays(root / "native", ids, ".scores.f32", 4)
    ref = np.load(root / "expected.npy", allow_pickle=False)
    if raw.shape != ref.shape or not np.allclose(raw, ref, atol=3e-5, rtol=0):
        raise ValueError("student score mismatch")
    expected = np.asarray(
        [[peak(p) for p in row] for row in standardize(ref.transpose(0, 2, 1))]
    )
    check_points(
        [[r["pred"][p][PRIMARY] for p in PARTS] for r in rows],
        expected[len(train) :],
        rows,
    )
    q3 = log_rows(root / "q3.log")
    teacher = verify_native(q3, ids, rows, 3, False)
    samples = np.asarray([r["samples_ms"] for r in native])
    if (
        samples.shape != (len(ids), 50)
        or not np.isfinite(samples).all()
        or samples.min() <= 0
    ):
        raise ValueError("expected 50 positive timings per input")
    encoded_ms = [r["student_ms"] for r in encoded[1:]]
    timing_report = dict(
        cached_p50_ms=float(np.median(samples)),
        cached_p95_ms=float(np.percentile(samples, 95)),
        after_vae_p95_ms=float(np.percentile(encoded_ms, 95)),
        after_vae_max_ms=float(np.max(encoded_ms)),
        n=len(ids),
        max_abs_score=float(abs(raw - ref).max()),
        cached_max_abs_px=check_points([r["points"] for r in native], expected, rows),
        encoded_max_abs_px=check_points([r["points"] for r in encoded], expected, rows),
        median_of_medians_ms=timing(native, "median_ms"),
        median_of_p95_ms=timing(native, "p95_ms"),
        warm={
            k: timing(encoded[1:], k) for k in ("encode_ms", "student_ms", "total_ms")
        },
        q3=teacher,
        q3_after_encode_ms=float(
            np.median([r["prefix_ms"] + r["readout_ms"] for r in q3[1:]])
        ),
    )
    (root / "timing.json").write_text(
        json.dumps(timing_report, allow_nan=False, indent=2) + "\n"
    )
    print(json.dumps(timing_report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path)
    parser.add_argument("root", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    action = prepare if args.prepare else verify if args.verify else run
    action(args.prior, args.root)
