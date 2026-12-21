"""Offline palm-conditioned joint fields on the frozen Scene Lab search split."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from qwen_image21_scene_draft import poses
from qwen_image21_scene_pivot_query import standardize
from qwen_image21_scene_search import (
    XY,
    arm_scale,
    fixtures,
    log_rows,
    peak,
    targets,
    validate,
)
from qwen_image21_scene_search_student import (
    SEEDS,
    forward,
    model_and_aux,
    read_arrays,
    validate_training,
)
from torch import nn
from torch.nn import functional as F

# Lock the primary and baseline before examining the held-out predictions.
METHODS = ("field", "vae_only", "translations")
JOINTS = ("elbow", "shoulder", "wrist")
IDENTITY = np.eye(3)[:2]


def write(path, value):
    path.write_text(json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n")


def transform(xy, matrix, flip):
    point = np.asarray(matrix) @ [*xy, 1]
    if flip:
        point[0] = 191 - point[0]
    if not ((point >= 0) & (point <= 191)).all():
        raise ValueError("landmark off frame")
    return point.tolist()


def arms_for(subjects, ids, split):
    """Never use provisional wrist estimates as training labels."""
    cuffs = {
        (r["id"], tuple(r["palm"])): r["pivot"]
        for near in (False, True)
        for r in poses(near)
        if r["split"] == split
    }
    estimates = {}
    if split == "test":
        file = (
            Path(__file__).resolve().parents[1]
            / "spec/fixtures/qwen_image21_scene_wrist_estimates.json"
        )
        estimates = json.loads(file.read_text())
    labels = {}
    for ident in ids:
        labels[ident] = []
        for index, a in enumerate(subjects[ident]["arms"]):
            if not a["clear"]:
                continue
            wrist = cuffs.get((ident, tuple(a["palm"])))
            source = "registered" if wrist is not None else "none"
            key = f"{ident}_arm{index}"
            if wrist is None and key in estimates:
                center = np.rint(np.mean([a["palm"], a["elbow"]], axis=0))
                wrist = (
                    center
                    + (np.mean([r["xy"] for r in estimates[key]], axis=0) - 127.5) / 4
                    - 0.5
                ).tolist()
                source = "estimate"
            labels[ident].append(
                dict(
                    index=index,
                    palm=a["palm"],
                    elbow=a["elbow"],
                    shoulder=a["shoulder"],
                    wrist=wrist,
                    reference=source,
                )
            )
    return labels


def transformed(arms, matrix, flip):
    return [
        dict(
            a,
            **{
                k: transform(a[k], matrix, flip)
                for k in ("palm", *JOINTS)
                if a[k] is not None
            },
        )
        for a in arms
    ]


def variants(labels, root):
    rng = np.random.default_rng(917)
    for j in range(17):
        for ident, arms in labels.items():
            m = IDENTITY.copy()
            if j:
                angle = rng.uniform(-0.72, 0.72)
                c, s = np.cos(angle), np.sin(angle)
                m[:, :2] = np.array([[c, -s], [s, c]]) @ np.diag(
                    rng.uniform([0.64, 0.74], [1.1, 1.08])
                )
                m[:, 2] = 95.5 - m[:, :2] @ [95.5, 95.5]
                points = (
                    np.array(
                        [
                            [*a[k], 1]
                            for a in arms
                            for k in ("palm", *JOINTS)
                            if a[k] is not None
                        ]
                    )
                    @ m.T
                )
                m[:, 2] += np.clip(
                    rng.uniform(-24, 24, 2), 5 - points.min(0), 186 - points.max(0)
                )
            base = f"{ident}_a{j}"
            for mirror in (False, True):
                yield dict(
                    id=base + ("_flip" if mirror else ""),
                    source=ident,
                    matrix=m.tolist(),
                    mirror=mirror,
                    pose=str((root / "augmented" / (base + ".png")).resolve()),
                )


def calibration(subjects, test):
    # Exploratory same-clip adaptation, isolated from the primary experiment.
    clip = [i for i in test if i.startswith("ninja22_")]
    keys = [clip[0], clip[len(clip) // 2]]

    def frame(i):
        return int(i.split("_")[1])

    evaluation = [i for i in clip if min(abs(frame(i) - frame(k)) for k in keys) > 4]
    labels = arms_for(subjects, keys, "test")
    for group in labels.values():
        for arm in group:
            if arm["reference"] == "estimate":
                arm.update(wrist=None, reference="none")
    return labels, evaluation


def prepare(prior, student, root):
    subjects, train, test = fixtures()
    validate(prior, train, test)
    validate_training(prior, student, train)
    labels = arms_for(subjects, train, "train")
    augment(prior, root, labels)
    (root / "calibration").mkdir()
    augment(prior, root / "calibration", calibration(subjects, test)[0])


def augment(prior, root, labels):
    import cv2

    records = list(variants(labels, root))
    (root / "augmented").mkdir()
    # Pixel centres on the 192 px annotation grid correspond to 256 px VAE inputs.
    convert = np.array([[4 / 3, 0, 1 / 6], [0, 4 / 3, 1 / 6], [0, 0, 1]])
    for v in records:
        transformed(labels[v["source"]], v["matrix"], v["mirror"])
        if v["mirror"]:
            continue
        src = prior / "frames" / (v["source"] + ".png")
        if np.array_equal(v["matrix"], IDENTITY):
            shutil.copyfile(src, v["pose"])
            continue
        image = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
        if image.shape[:2] != (256, 256):
            raise ValueError("unexpected frame dimensions")
        matrix = convert @ np.vstack([v["matrix"], [0, 0, 1]]) @ np.linalg.inv(convert)
        warped = cv2.warpAffine(
            image,
            matrix[:2],
            (256, 256),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        if not cv2.imwrite(v["pose"], warped):
            raise OSError(v["pose"])
    write(root / "aug.json", records)


def load_prior(student):
    model, _ = model_and_aux()
    data = (student / "features.q3s").read_bytes()
    if data[:4] != b"Q3S1" or len(data) != 4 + 4 * sum(
        p.numel() for p in model.parameters()
    ):
        raise ValueError("invalid Q3S1")
    vector = torch.from_numpy(np.frombuffer(data, "<f4", offset=4).copy())
    if not torch.isfinite(vector).all():
        raise ValueError("nonfinite Q3S1")
    nn.utils.vector_to_parameters(vector, model.parameters())
    return model.requires_grad_(False).eval()


def features(model, z):
    z = torch.from_numpy(z)
    scores = forward(model, z)[0]
    return (
        torch.cat([F.normalize(z, dim=2, eps=1e-8).transpose(1, 2) * 8, scores], dim=1)
        .reshape(-1, 68, 16, 16)
        .contiguous()
    )


def supervise(arms):
    # Supervise displacements only in the neighbourhood of a labelled palm.
    d2 = ((XY[:, None] - np.array([a["palm"] for a in arms])) ** 2).sum(2)
    nearest = d2.argmin(1)
    weight = np.exp(-d2.min(1) / (2 * 10**2)) * (d2.min(1) <= 24**2)
    answer = np.zeros((256, 3, 2), np.float32)
    mask = np.zeros_like(answer)
    for i, a in enumerate(arms):
        w = weight * (nearest == i)
        for j, k in enumerate(JOINTS):
            if a[k] is None:
                continue
            if k == "wrist" and a["reference"] != "registered":
                raise ValueError("provisional wrist label in training")
            answer[nearest == i, j] = (np.asarray(a[k]) - XY[nearest == i]) / 48
            mask[:, j] += (w / w.sum())[:, None]
    return np.stack([answer.reshape(256, 6), mask.reshape(256, 6)])


class Field(nn.Module):
    def __init__(self):
        super().__init__()
        self.start = nn.Conv2d(68, 32, 1)
        self.blocks = nn.ModuleList(
            [nn.Conv2d(32, 32, 3, padding=d, dilation=d) for d in (1, 2, 4)]
        )
        self.head = nn.Conv2d(32, 6, 1)

    def forward(self, x):
        h = F.relu(self.start(x))
        for block in self.blocks:
            h = F.relu(h + block(h))
        return self.head(h).flatten(2).transpose(1, 2)


def checked_views(prior, root, labels):
    extra = list(variants(labels, root))
    if json.loads((root / "aug.json").read_text()) != extra or [
        r["id"] for r in log_rows(root / "aug.log")
    ] != [v["id"] for v in extra]:
        raise ValueError("unexpected augmentation partition")
    for v in extra[: 2 * len(labels) : 2]:
        if (root / "latents" / (v["id"] + ".latent.f32")).read_bytes() != (
            prior / "vae" / (v["source"] + ".latent.f32")
        ).read_bytes():
            raise ValueError("identity augmentation differs from reference")
    return extra


def training_views(prior, student, root, labels, adapt=False):
    """Return the same validated cached views for palm and torso training."""
    records = validate_training(prior, student, list(labels))
    extra = checked_views(prior, root, labels)
    for v in records:
        m = IDENTITY.copy()
        m[:, 2] = np.array([v["dx"], v["dy"]]) * 0.75
        v["matrix"] = m.tolist()
    # Identity and its mirror are already present in the translation set.
    extra = extra[2 * len(labels) :]
    groups = [(student / "taps", records), (root / "latents", extra)]
    if adapt:
        subjects, _, test = fixtures()
        anchors, _ = calibration(subjects, test)
        views = checked_views(prior, root / "calibration", anchors)
        groups.append((root / "calibration" / "latents", views))
        labels = {**labels, **anchors}
    z = np.concatenate(
        [
            read_arrays(folder, [v["id"] for v in group], ".latent.f32", 64)
            for folder, group in groups
        ]
    )
    return z, [v for _, views in groups for v in views], labels, len(records)


def inputs(prior, student, root, labels, adapt=False):
    z, views, labels, n = training_views(prior, student, root, labels, adapt)
    y = torch.from_numpy(
        np.stack(
            [
                supervise(transformed(labels[v["source"]], v["matrix"], v["mirror"]))
                for v in views
            ]
        )
    )
    return features(load_prior(student), z), y, n


def fit(x, y, n, method, seed, steps=320):
    torch.manual_seed(seed)
    model = Field()
    if method == "translations":
        x, y = x[:n], y[:n]
    if method == "vae_only":
        x = x.clone()
        x[:, 64:] = 0
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=0.00015
    )
    for _ in range(steps):
        indices = torch.randint(len(x), (16,))
        target, weight = y[indices].unbind(1)
        loss = ((model(x[indices]) - target).square() * weight).sum() / weight.sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
    print(method, seed, float(loss.detach()), flush=True)
    return model.eval()


def train(prior, student, root, adapt=False):
    subjects, ids, test = fixtures()
    validate(prior, ids, test)
    x, y, n = inputs(prior, student, root, arms_for(subjects, ids, "train"), adapt)
    if adapt:
        root = root / "calibration"
    for method in ("field",) if adapt else METHODS:
        for seed in SEEDS:
            model = fit(x, y, n, method, seed)
            values = (
                nn.utils.parameters_to_vector(model.parameters())
                .detach()
                .numpy()
                .astype("<f4")
            )
            if not np.isfinite(values).all():
                raise ValueError("nonfinite model")
            with (root / f"{method}-{seed}.qcf").open("xb") as f:
                f.write(b"QCF1" + values.tobytes())
    shutil.copyfile(root / f"field-{SEEDS[0]}.qcf", root / "arm.qcf")


def predict(field, clicks):
    clicks = np.asarray(clicks, dtype=float)
    if (
        clicks.ndim != 2
        or clicks.shape[1] != 2
        or not ((0 <= clicks) & (clicks <= 191)).all()
    ):
        raise ValueError("invalid click coordinates")
    grid = np.clip((clicks - 5.5) / 12, 0, 15)
    x, y = grid.astype(int).T
    fx, fy = (grid - grid.astype(int)).T[:, :, None]
    x1, y1 = np.minimum(x + 1, 15), np.minimum(y + 1, 15)
    upper = field[y * 16 + x] * (1 - fx) + field[y * 16 + x1] * fx
    lower = field[y1 * 16 + x] * (1 - fx) + field[y1 * 16 + x1] * fx
    return np.clip(
        clicks[:, None, :] + 48 * (upper * (1 - fy) + lower * fy).reshape(-1, 3, 2),
        0,
        191,
    )


def cases(arms):
    for a in arms:
        yield a, 0, a["palm"]
        for radius in (6, 12):
            for angle in np.arange(8) * np.pi / 4:
                xy = np.array(a["palm"]) + radius * np.array(
                    [np.cos(angle), np.sin(angle)]
                )
                yield a, radius, np.clip(xy, 0, 191).tolist()


def rows_for(prior, adapt=False):
    subjects, train, test = fixtures()
    keys = validate(prior, train, test)[len(train) :]
    if adapt:
        _, test = calibration(subjects, test)
        keys = [k for k in keys if k.removesuffix("_flip") in test]
    labels = arms_for(subjects, test, "test")
    return [
        dict(
            id=k,
            arms=transformed(
                labels[k.removesuffix("_flip")], IDENTITY, k.endswith("_flip")
            ),
        )
        for k in keys
    ]


def requests(rows):
    return [
        dict(id=r["id"], clicks=[xy for a, d, xy in cases(r["arms"])]) for r in rows
    ]


def fields(x, root, method, seed):
    model = Field().eval()
    data = (root / f"{method}-{seed}.qcf").read_bytes()
    if data[:4] != b"QCF1" or len(data) != 4 + 4 * sum(
        p.numel() for p in model.parameters()
    ):
        raise ValueError("invalid field export")
    nn.utils.vector_to_parameters(
        torch.from_numpy(np.frombuffer(data, "<f4", offset=4).copy()),
        model.parameters(),
    )
    if method == "vae_only":
        x = x.clone()
        x[:, 64:] = 0
    out = model(x).detach().numpy()
    if not np.isfinite(out).all():
        raise ValueError("nonfinite field")
    return out


def controls(rows, maps):
    subjects, train, _ = fixtures()
    radius, sigma = arm_scale([targets(subjects[i], False) for i in train])
    arms = [a for group in arms_for(subjects, train, "train").values() for a in group]
    offset = np.array(
        [
            np.median(
                [np.subtract(a[k], a["palm"]) for a in arms if a[k] is not None], axis=0
            )
            for k in JOINTS
        ]
    )
    fixed, free, linked = [], [], []
    for row, m in zip(rows, maps, strict=True):
        palm, elbow, shoulder = [peak(channel) for channel in m[:3]]
        row["free"] = np.array([palm, elbow, shoulder, (palm + elbow) / 2]).tolist()
        static, global_points, reranked = [], [], []
        for _, _, xy in cases(row["arms"]):
            static.append(np.clip(xy + offset * [-1 if xy[0] < 95.5 else 1, 1], 0, 191))
            global_points.append(row["free"][1:])
            distance = np.linalg.norm(XY - xy, axis=1)
            e = peak(m[1] - 0.5 * ((distance - radius) / sigma) ** 2)
            reranked.append([e, shoulder, (xy + e) / 2])
        fixed.append(np.array(static))
        free.append(np.array(global_points))
        linked.append(np.array(reranked))
    return dict(geometry=fixed, free=free, linked=linked)


def observations(rows, predictions):
    for row, points in zip(rows, predictions, strict=True):
        for (arm, radius, xy), pred in zip(cases(row["arms"]), points, strict=True):
            errors = {
                k: float(np.linalg.norm(np.subtract(p, arm[k])))
                for k, p in zip(JOINTS, pred, strict=True)
                if arm[k] is not None
            }
            if arm["wrist"] is not None:
                errors["midpoint"] = float(
                    np.linalg.norm((xy + np.asarray(pred[0])) / 2 - arm["wrist"])
                )
            if len(row["arms"]) == 2:
                other = next(a for a in row["arms"] if a["index"] != arm["index"])
                errors["selected"] = bool(
                    errors["elbow"]
                    < np.linalg.norm(np.subtract(pred[0], other["elbow"]))
                )
            yield dict(
                id=row["id"],
                arm=arm["index"],
                dual=len(row["arms"]) == 2,
                reference=arm["reference"],
                radius=radius,
                **errors,
            )


def summary(obs):
    total = len(obs)
    result = dict(n=total)
    for k in JOINTS[:2]:
        result[k] = sum(r[k] <= 12 for r in obs)
        result[k + "_median"] = float(np.median([r[k] for r in obs]))
    result["joint"] = sum(max(r["elbow"], r["shoulder"]) <= 12 for r in obs)
    if obs[0]["radius"] == 0:
        dual = {r["id"] for r in obs if r["dual"]}
        result["dual"] = len(dual)
        result["both_selected"] = sum(
            all(r["selected"] for r in obs if r["id"] == ident) for ident in dual
        )
        result["both"] = sum(
            all(r["elbow"] <= 12 for r in obs if r["id"] == ident) for ident in dual
        )
    for source in ("registered", "estimate"):
        group = [r for r in obs if r["reference"] == source]
        if group:
            result[source] = {"n": len(group)}
            for k in ("wrist", "midpoint"):
                values = np.array([r[k] for r in group])
                result[source][k] = dict(
                    median=float(np.median(values)), hits=int((values <= 6).sum())
                )
    return result


def score(rows, predictions):
    obs = list(observations(rows, predictions))
    result = {}
    for flip in (False, True):
        group = [r for r in obs if r["id"].endswith("_flip") == flip]
        for key, part in [
            ("center", [r for r in group if not r["radius"]]),
            (
                "cross",
                [
                    r
                    for r in group
                    if not r["radius"] and r["id"].startswith("ninja22_")
                ],
            ),
            (
                "near",
                [
                    r
                    for r in group
                    if not r["radius"] and r["id"].startswith("ninja21_")
                ],
            ),
            ("jitter6", [r for r in group if r["radius"] == 6]),
            ("jitter12", [r for r in group if r["radius"] == 12]),
        ]:
            if part:
                result[key + ("_flip" if flip else "")] = summary(part)
    return result


def wrong_image(rows, field):
    # Preserve click, clip and orientation. Average over all other images.
    # Exclude mirrors as independent trials and give each target arm equal weight.
    results = []
    for row in rows:
        if row["id"].endswith("_flip"):
            continue
        other = [
            f
            for r, f in zip(rows, field, strict=True)
            if r["id"] != row["id"]
            and r["id"][:7] == row["id"][:7]
            and not r["id"].endswith("_flip")
        ]
        for a in row["arms"]:
            pred = np.array([predict(f, [a["palm"]])[0] for f in other])
            results.append(
                [
                    float(np.mean(np.linalg.norm(pred[:, i] - a[k], axis=1) <= 12))
                    for i, k in enumerate(JOINTS[:2])
                ]
            )
    return dict(
        n=len(results),
        elbow=sum(r[0] for r in results),
        shoulder=sum(r[1] for r in results),
    )


def evaluate(prior, student, root, adapt=False):
    rows = rows_for(prior, adapt)
    if adapt:
        root = root / "calibration"
    keys = [r["id"] for r in rows]
    x = features(
        load_prior(student), read_arrays(prior / "vae", keys, ".latent.f32", 64)
    )
    raw = x[:, 64:].flatten(2).numpy()
    saved = read_arrays(student / "native", keys, ".scores.f32", 4)
    np.testing.assert_allclose(raw.transpose(0, 2, 1), saved, rtol=0, atol=5e-5)
    baseline = controls(rows, standardize(raw))
    metrics = {k: score(rows, v) for k, v in baseline.items()}
    queries = requests(rows)
    for method in ("field", "before") if adapt else METHODS:
        metrics[method] = {}
        for seed in SEEDS:
            field = (
                fields(x, root.parent, "field", seed)
                if method == "before"
                else fields(x, root, method, seed)
            )
            points = [
                predict(f, r["clicks"]) for f, r in zip(field, queries, strict=True)
            ]
            metrics[method][seed] = score(rows, points)
            metrics[method][seed]["wrong_image"] = wrong_image(rows, field)
            if method == "field" and seed == SEEDS[0]:
                write(
                    root / "center.json",
                    [r for r in observations(rows, points) if not r["radius"]],
                )
    write(root / "metrics.json", metrics)
    write(root / "requests.json", queries)


def timing(values):
    a = np.asarray(values, dtype=float)
    if not np.isfinite(a).all() or not (a > 0).all():
        raise ValueError("invalid timing")
    return dict(n=a.size, p50=float(np.median(a)), p95=float(np.percentile(a, 95)))


def check_native(rows, queries, expected, actual, log):
    if [o["id"] for o in log] != [r["id"] for r in rows] or queries != requests(rows):
        raise ValueError("wrong frames or click order")
    if expected.shape != actual.shape or expected.shape != (len(rows), 256, 6):
        raise ValueError("invalid field shape")
    np.testing.assert_allclose(expected, actual, rtol=0, atol=1e-5, equal_nan=False)
    expected_points = []
    actual_points = []
    max_error = 0
    for q, f, g, o in zip(queries, expected, actual, log, strict=True):
        if len(o["field_ms"]) != 30 or len(o["click_ms"]) != 30:
            raise ValueError("incomplete native run")
        reference = predict(f, q["clicks"])
        points = np.array(o["points"])
        if reference.shape != points.shape:
            raise ValueError("wrong number of native points")
        np.testing.assert_allclose(
            points, predict(g, q["clicks"]), rtol=0, atol=1e-8, equal_nan=False
        )
        np.testing.assert_allclose(
            points, reference, rtol=0, atol=0.0005, equal_nan=False
        )
        expected_points.append(reference)
        actual_points.append(points)
        max_error = max(max_error, float(abs(reference - points).max()))
    gold = observations(rows, expected_points)
    real = observations(rows, actual_points)
    for a, b in zip(gold, real, strict=True):
        for k, limit in zip((*JOINTS, "midpoint"), (12, 12, 6, 6), strict=True):
            if k in a and (a[k] <= limit) != (b[k] <= limit):
                raise ValueError("hit decision changed")
    return dict(
        max_abs_field=float(abs(expected - actual).max()),
        max_abs_position=max_error,
        clicks=sum(len(q["clicks"]) for q in queries),
        frames=len(rows),
        field_ms=timing([o["field_ms"] for o in log]),
        click_ms=timing([o["click_ms"] for o in log]),
    )


def verify(prior, student, root, adapt=False):
    rows = rows_for(prior, adapt)
    ids = [r["id"] for r in rows]
    fresh = log_rows(root / "fresh.log")
    _, train, test = fixtures()
    if [r["id"] for r in fresh] != validate(prior, train, test):
        raise ValueError("missing independent VAE replays")
    for r in fresh:
        name = r["id"] + ".latent.f32"
        if (root / "fresh" / name).read_bytes() != (prior / "vae" / name).read_bytes():
            raise ValueError("fresh VAE latent mismatch")
    if adapt:
        root = root / "calibration"
    if (root / "arm.qcf").read_bytes() != (root / f"field-{SEEDS[0]}.qcf").read_bytes():
        raise ValueError("wrong exported seed")
    log = log_rows(root / "native.log")
    queries = json.loads((root / "requests.json").read_text())
    actual = read_arrays(root / "native", ids, ".field.f32", 6)
    x = features(
        load_prior(student), read_arrays(prior / "vae", ids, ".latent.f32", 64)
    )
    expected = fields(x, root, "field", SEEDS[0])
    stats = check_native(rows, queries, expected, actual, log)
    stats["png_encode_ms"] = timing([r["encode_ms"] for r in fresh if r["id"] in ids])
    actual_scores = score(rows, [np.array(r["points"]) for r in log])
    recorded = json.loads((root / "metrics.json").read_text())["field"][str(SEEDS[0])]
    for k, group in actual_scores.items():
        for metric in ("elbow", "shoulder", "joint", "both", "both_selected"):
            if recorded[k].get(metric) != group.get(metric):
                raise ValueError("native metrics differ from report")
    controls(rows, standardize(x[:, 64:].flatten(2).numpy()))
    (root / "frames").mkdir(exist_ok=True)
    for row, f in zip(rows, actual, strict=True):
        row["field"] = f.tolist()
        if adapt:
            row["before"] = read_arrays(
                root.parent / "native", [row["id"]], ".field.f32", 6
            )[0].tolist()
        if not row["id"].endswith("_flip"):
            shutil.copyfile(
                prior / "frames" / (row["id"] + ".png"),
                root / "frames" / (row["id"] + ".png"),
            )
    write(root / "click.json", dict(rows=rows))
    write(root / "verified.json", stats)
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path)
    parser.add_argument("student", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=("prepare", "train", "verify"))
    parser.add_argument("--adapt", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    paths = (args.prior, args.student, args.root)
    if args.action == "prepare":
        prepare(*paths)
    elif args.action == "train":
        train(*paths, adapt=args.adapt)
        evaluate(*paths, adapt=args.adapt)
    else:
        verify(*paths, adapt=args.adapt)
