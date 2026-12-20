"""Learn sparse residuals in cached post-SiLU VAE fields, without denoising.

Only opposite-video, non-evaluation frames enter each fit. The arm in the
videos is rigid. A curved, compressed strip is an explicit synthetic prior
for the crease head. A second head sees missing real background patches
with known clean targets. All edits are applied before native projection.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import torch
from torch import nn
from safetensors import safe_open

from qwen_image21_scene_bend_depth import (
    ANGLES,
    ARMS,
    GRID,
    MODELS,
    norm,
    ramp,
    rigs,
    rotate,
    radians,
    sample,
)

LABELS = (
    Path(__file__).resolve().parents[1] / "spec/fixtures/qwen_image21_scene_arms.json"
)
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
LEVELS = (30, 40, 55, 70, 80, 100, 110, 130)
SEED = 1279


def training_keys(test_video):
    if test_video not in ("21", "22"):
        raise ValueError("unknown video")
    return [
        k
        for k in sorted(json.loads(LABELS.read_text()))
        if k not in ARMS and k[5:7] != test_video
    ]


def allowed(rig, d):
    # Protect both anchor disks and the rotated 11x11 tracking patch,
    # including the radius of the last decoder projection.
    return (
        (norm(GRID - rig["body"]) > 14)
        & (norm(GRID - rig["shoulder"]) > 9)
        & (norm(GRID - rig["targets"][str(d)]) > 10)
    )


def buckle(u, v, load, light):
    """Synthetic strip. Amplitude grows and spacing decreases under load.

    u is longitudinal distance from the elbow in pixels. v increases toward
    the inside of the elbow. A curved cross-section and asymmetric light
    produce a bright flank and a shaded trough. Only the trainer uses this.
    """
    phase = (
        2 * np.pi * (u + 0.19 * v + 0.018 * v * v + 1.25 * load) / (10.8 - 2.3 * load)
    )
    slope = load * np.sin(phase)
    return (np.clip(light, 18, 55) / 32) ** 0.55 * (
        16 * slope / np.sqrt(1 + slope * slope) + 4.5 * load * np.cos(phase)
    )


def projection(weights):
    with safe_open(
        weights / "vae/diffusion_pytorch_model.safetensors", framework="pt"
    ) as f:
        w = f.get_tensor("decoder.conv_out.weight").float().numpy()
        b = f.get_tensor("decoder.conv_out.bias").float().numpy()
    # DC response of the frozen local projection, used as a descriptor of
    # the feature vectors. Inference never reads a decoded image.
    return w, LUMA @ w[:3].sum((2, 3)) * 127.5, float((1 + LUMA @ b[:3]) * 127.5)


def features(cache, model, key):
    c = 144 if model == "qwen" else 128
    z = np.fromfile(cache / "features" / model / (key + ".f32"), "<f4").reshape(
        192, 192, c
    )
    if not np.isfinite(z).all():
        raise ValueError("nonfinite features")
    return z


class LocalHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.phase = nn.Linear(4, 40)
        self.crease = nn.Sequential(nn.Linear(40, 32), nn.SiLU(), nn.Linear(32, 1))
        self.mix = nn.Sequential(
            nn.Linear(9, 28), nn.SiLU(), nn.Linear(28, 20), nn.SiLU(), nn.Linear(20, 1)
        )
        nn.init.uniform_(self.phase.weight, -2, 2)

    def shade(self, x):
        return self.crease(torch.sin(self.phase(x)))[:, 0]

    def blend(self, x):
        return torch.sigmoid(self.mix(x)[:, 0])


def crease_input(u, v, load, light):
    return np.column_stack(
        (
            u / 3.5,
            v / 8,
            np.broadcast_to(load, u.shape),
            np.clip((light - 32) / 24, -1, 1),
        )
    ).astype("f")


def descriptor(current, proposal, context, roughness, depth):
    a = (current - context) / 24
    b = (proposal - context) / 24
    return (
        np.column_stack(
            (
                a,
                b,
                abs(a),
                abs(b),
                abs(a - b),
                roughness / 6,
                (context - 150) / 80,
                depth / 10,
                np.sign(a) * np.minimum(abs(a), 1),
            )
        )
        .clip(-8, 8)
        .astype("f")
    )


def contextual(gray, hidden):
    # Robust local plate estimate excludes all potentially missing features.
    valid = (~hidden).astype("f")
    mass = ndi.gaussian_filter(valid, 10)
    avg = ndi.gaussian_filter(gray * valid, 10) / np.maximum(0.001, mass)
    return avg, mass


def choose_offset(gray, hidden, context, xy):
    # Translate a coherent patch. Rank by agreement to visible surroundings
    # and penalize bringing the subject or the frame boundary into the hole.
    y, x = xy
    dy, dx = np.mgrid[-42:43:7, -42:43:7].reshape(2, -1)
    pick = np.hypot(dx, dy) >= 13
    dx, dy = dx[pick], dy[pick]
    ys = y[None, ::5] + dy[:, None]
    xs = x[None, ::5] + dx[:, None]
    yc, xc = ys.clip(0, 191), xs.clip(0, 191)
    bad = (ys != yc) | (xs != xc) | hidden[yc, xc]
    err = np.minimum(abs(gray[yc, xc] - context[y[::5], x[::5]]), 45)
    cost = (err + bad * 120).mean(1) + 0.08 * np.hypot(dx, dy)
    best = cost.argmin()
    yy, xx = y + dy[best], x + dx[best]
    cy, cx = yy.clip(0, 191), xx.clip(0, 191)
    valid = (yy == cy) & (xx == cx) & ~hidden[cy, cx]
    return cy, cx, valid


def plate_inputs(gray, bent, hidden, hole):
    context, mass = contextual(gray, hidden)
    y, x = np.nonzero(hole)
    yy, xx, ok = choose_offset(gray, hidden, context, (y, x))
    depth = ndi.distance_transform_edt(hole)[y, x]
    high = abs(bent - ndi.gaussian_filter(bent, 1.5))
    desc = descriptor(bent[y, x], gray[yy, xx], context[y, x], high[y, x], depth)
    return desc, (y, x), (yy, xx), ok & (mass[y, x] > 0.04)


def train_data(cache, m, keys, proj, rng):
    """Create known missing-patch examples and collect actual sleeve vectors."""
    w, dc, b = proj
    labels = json.loads(LABELS.read_text())
    sleeves = []
    rows = []
    for key in keys:
        z = features(cache, m, key)
        gray = z @ dc + b
        for arm in labels[key]["arms"]:
            if not arm["clear"]:
                continue
            e = np.array(arm["elbow"])
            u = np.subtract(arm["palm"], e)
            u = u / norm(u)
            delta = GRID - e
            along = delta @ u
            area = (
                (abs(along) < 10)
                & (norm(delta - along[..., None] * u) < 7)
                & (gray > 15)
                & (gray < 65)
            )
            sleeves.append(z[area])
        # Simulate vacancies only where the original plate is observable.
        subject = ndi.binary_dilation(gray < 85, iterations=2)
        centers = np.argwhere(
            (ndi.distance_transform_edt(~subject) > 13)
            & (GRID[..., 1] > 75)
            & (GRID[..., 1] < 175)
            & (GRID[..., 0] > 16)
            & (GRID[..., 0] < 175)
        )
        if not len(centers):
            continue
        dark = np.argwhere(gray < 65)
        for i in range(4):
            y0, x0 = centers[rng.integers(len(centers))]
            angle = rng.uniform(-1, 1)
            dx, dy = rotate(GRID - [x0, y0], angle).transpose(2, 0, 1)
            hole = (dx / 12) ** 2 + (dy / 8) ** 2 < 1
            hidden = subject | ndi.binary_dilation(hole, iterations=2)
            nearest = ndi.distance_transform_edt(
                hidden, return_distances=False, return_indices=True
            )
            a = np.nonzero(hole)
            iy, ix = nearest[:, a[0], a[1]]
            # Stretched boundary samples, surviving finger fragments and
            # intact controls all occur in the same optimization batches.
            if i == 3:
                iy, ix = a
            elif len(dark):
                fringe = (dx[a] > rng.integers(3, 10)) & (np.cos(dy[a] * 1.35) > -0.3)
                pts = dark[rng.integers(len(dark), size=fringe.sum())]
                iy[fringe], ix[fringe] = pts.T
            damaged = gray.copy()
            damaged[a] = gray[iy, ix]
            desc, idx, donor, ok = plate_inputs(gray, damaged, hidden, hole)
            target = z[idx][ok]
            # Relative feature residuals. An exact clean plate exists here.
            one = z[iy, ix][ok] - target
            two = z[donor][ok] - target

            # Store the three quadratic coefficients of the squared error
            # for any gate value. Both feature and visible DC errors matter.
            def metric(a, b):
                return (a * b).mean(1) * 1200 + (a @ dc) * (b @ dc) / 64

            rows.append(
                np.column_stack(
                    (desc[ok], metric(one, one), metric(two, two), metric(one, two))
                )
            )
    if not rows:
        raise ValueError("no plate supervision")
    vectors = np.concatenate(sleeves) if sleeves else np.empty((0, len(dc)), dtype="f")
    return vectors, np.concatenate(rows).astype("f")


def sleeve_direction(sleeve, proj):
    if not len(sleeve):
        raise ValueError("no sleeve training features")
    w, dc, _ = proj
    # A unit of change along the measured local light/texture covariance
    # in hidden space. Keep every Qwen alpha projection tap orthogonal.
    centered = sleeve.astype(float) - sleeve.mean(0, dtype=float)
    direction = centered.T @ (centered @ dc)
    if w.shape[0] == 4:
        basis = np.linalg.qr(w[3].astype(float).reshape(len(dc), 9))[0]
        direction -= basis @ (basis.T @ direction)
    if direction @ dc < 1e-6:
        raise ValueError("no observable sleeve contrast")
    return (direction / (direction @ dc)).astype("f")


def crease_pairs(sleeve, proj, rng, levels, n):
    _, dc, b = proj
    u, v = rng.uniform(-16, 16, (2, n))
    light = sleeve[rng.integers(len(sleeve), size=n)] @ dc + b
    load = rng.choice(levels, size=n) / 120
    return torch.from_numpy(crease_input(u, v, load, light)), torch.tensor(
        buckle(u, v, load, light) / 16, dtype=torch.float32
    )


def plate_loss(g, z):
    return (
        (1 - g).square() * z[:, 9] + g.square() * z[:, 10] + 2 * g * (1 - g) * z[:, 11]
    ).clamp_min(0)


def fit(cache, model, test_video, proj, output, steps):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    all_keys = training_keys(test_video)
    val_keys = all_keys[::6]
    train_keys = [k for k in all_keys if k not in val_keys]
    sleeve, train = train_data(cache, model, train_keys, proj, rng)
    _, val = train_data(cache, model, val_keys, proj, rng)
    direction = sleeve_direction(sleeve, proj)
    x, y = crease_pairs(sleeve, proj, rng, LEVELS, 32768)
    vx, vy = crease_pairs(sleeve, proj, rng, ANGLES[1:], 4096)
    train, val = torch.from_numpy(train), torch.from_numpy(val)
    net = LocalHeads()
    opt = torch.optim.AdamW(net.parameters(), lr=0.006, weight_decay=0.0001)
    for step in range(steps):
        ids = torch.randint(len(x), (768,))
        patch = train[torch.randint(len(train), (768,))]
        fold = (net.shade(x[ids]) - y[ids]).square().mean()
        gate = net.blend(patch[:, :9])
        error = plate_loss(gate, patch)
        loss = fold + torch.log1p(error).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():

        def rms(a):
            return float(a.square().mean().sqrt())

        stats = dict(
            train=train_keys,
            validation=val_keys,
            test_video=test_video,
            steps=steps,
            sleeve_samples=len(sleeve),
            plate_samples=len(train),
            val_samples=len(val),
            parameters=sum(p.numel() for p in net.parameters()),
            shade_null=16 * rms(vy),
            shade_fit=16 * rms(net.shade(vx) - vy),
            plate_null=float(val[:, 9].mean()),
            plate_donor=float(val[:, 10].mean()),
            plate_fit=float(plate_loss(net.blend(val[:, :9]), val).mean()),
        )
    if not np.isfinite(stats["shade_fit"] + stats["plate_fit"]):
        raise ValueError("invalid fit")
    output.mkdir(parents=True, exist_ok=True)
    (output / "fit.json").write_text(json.dumps(stats, indent=2) + "\n")
    np.savez(
        output / "model.npz",
        direction=direction,
        **{k: v.detach().numpy() for k, v in net.state_dict().items()},
    )
    print(
        model,
        test_video,
        {k: v for k, v in stats.items() if k not in ("train", "validation")},
        flush=True,
    )


def load_heads(root, video):
    meta = json.loads((root / "fit.json").read_text())
    if meta["test_video"] != video or sorted(
        meta["train"] + meta["validation"]
    ) != training_keys(video):
        raise ValueError("wrong training split")
    net = LocalHeads()
    with np.load(root / "model.npz", allow_pickle=False) as weights:
        net.load_state_dict({k: torch.from_numpy(weights[k]) for k in net.state_dict()})
        direction = weights["direction"]
    return net.eval(), direction


def regions(rig, d, mask, field, gray, bent):
    from qwen_image21_scene_bend_depth import support

    _, nearest = support(rig, mask)
    changed = norm(field - GRID) > 0.5
    vacated = changed & np.all(field == nearest, axis=-1)
    arrived = changed & ~vacated
    moved = sample(mask[..., None], field)[..., 0] > 0.98
    elbow = GRID - rig["elbow"]
    axis = np.subtract(rig["palm"], rig["elbow"])
    local = allowed(rig, d)
    cloth = local & moved & (bent < 80) & (norm(elbow) < 17) & ~vacated
    # The estimated silhouette can end before the last fingertip. Include
    # stationary fragments only inside a narrow distal extension of the arm.
    a = axis / norm(axis)
    tip = GRID - rig["palm"]
    distal = (
        (tip @ a >= -0.52 * norm(axis))
        & (tip @ a <= 17)
        & (abs(tip @ rotate(a, np.pi / 2)) <= 14)
        & (norm(tip) < 21)
    )
    # A thumb can be nearly perpendicular to the forearm, beyond the
    # longitudinal box. Follow only low-luminance, palm-connected features.
    near = (norm(tip) <= 26) & (tip @ a >= -0.55 * norm(axis))
    dark = near & (gray < 78)
    fingers = ndi.binary_propagation(
        dark & (norm(tip) <= 8), structure=np.ones((3, 3)), mask=dark
    )
    missing = ndi.binary_dilation((distal & (vacated | mask)) | fingers, iterations=4)
    hole = missing & local & ~ndi.binary_dilation(arrived | cloth, iterations=2)
    return cloth, hole


@torch.inference_mode()
def predict(z, proj, rig, d, mask, field, heads):
    net, direction = heads
    zero = np.zeros_like(z)
    if not d:
        return zero, zero, dict(crease=0, plate=0)
    _, dc, b = proj
    gray = z @ dc + b
    bent = sample(gray[..., None], field)[..., 0]
    cloth, hole = regions(rig, d, mask, field, gray, bent)
    angle = radians(rig, d)
    axis = rotate(np.subtract(rig["palm"], rig["elbow"]), angle)
    axis /= norm(axis)
    elbow = GRID - rig["elbow"]
    u = elbow @ axis
    v = elbow @ rotate(axis, np.sign(angle) * np.pi / 2)
    weight = ramp((ndi.distance_transform_edt(cloth) - 1) / 3) * (
        0.5 + 0.5 * ramp((v + 8) / 10)
    )
    pick = weight > 0
    light = ndi.gaussian_filter(bent.clip(15, 60), 1.5)
    x = crease_input(u[pick], v[pick], d / 120, light[pick])
    shade = (16 * net.shade(torch.from_numpy(x)).numpy()).clip(-18, 18)
    residual = zero.copy()
    residual[pick] = (shade * weight[pick])[:, None] * direction
    donor = zero
    if hole.any():
        hidden = ndi.binary_dilation(mask | (gray < 85) | hole, iterations=2)
        desc, idx, patch, ok = plate_inputs(gray, bent, hidden, hole)
        g = net.blend(torch.from_numpy(desc)).numpy()
        fade = ramp(ndi.distance_transform_edt(hole)[idx] / 2)
        delta = (z[patch] - sample(z, field[idx])) * (ok * fade)[:, None]
        residual[idx] = delta * g[:, None]
        donor[idx] = delta
    return (
        residual,
        donor,
        dict(crease=int(pick.sum()), plate=int(np.any(donor != 0, axis=-1).sum())),
    )


def save_delta(directory, name, delta):
    if not np.isfinite(delta).all():
        raise ValueError("nonfinite prediction")
    directory.mkdir(parents=True, exist_ok=True)
    flat = delta.reshape(192 * 192, -1)
    loc = np.flatnonzero(np.any(flat != 0, axis=1)).astype("<i4")
    loc.tofile(directory / (name + ".idx"))
    flat[loc].astype("<f4").tofile(directory / (name + ".f32"))


def run(cache, base, out, weights):
    from qwen_image21_scene_bend_depth import check_fields

    registered = rigs()
    if json.loads((base / "rigs.json").read_text()) != registered:
        raise ValueError("registration mismatch")
    maps = {k: check_fields(base, k, r, cache) for k, r in registered.items()}
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "baseline").exists():
        (out / "baseline").symlink_to(base.resolve(), target_is_directory=True)
    if not (out / "baseline").samefile(base):
        raise ValueError("gallery baseline mismatch")
    (out / "frames.txt").write_text(
        "".join(f"{k}-{d}\n" for k in registered for d in ANGLES)
    )
    counts = {}
    for model in MODELS:
        proj = projection(weights[model])
        nets = {}
        for test in ("21", "22"):
            path = out / "nets" / model / test
            fit(cache, model, test, proj, path, 850)
            nets[test] = load_heads(path, test)
        counts[model] = {}
        for key, rig in registered.items():
            mask, fields = maps[key]
            z = features(cache, model, key)
            for d in ANGLES:
                name = f"{key}-{d}"
                delta, donor, counts[model][name] = predict(
                    z, proj, rig, d, mask, fields[d], nets[key[5:7]]
                )
                for variant, data in [("corrected", delta), ("donor", donor)]:
                    save_delta(out / (variant + "-deltas") / model, name, data)
        print(model, "predicted", len(counts[model]), flush=True)
    (out / "counts.json").write_text(json.dumps(counts, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "base", "out", "qwen", "ideogram"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(
        args.cache,
        args.base,
        args.out,
        {m: getattr(args, m) for m in MODELS},
    )
