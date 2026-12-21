"""Probe torso-guided joint placement on cached Qwen Scene Lab views."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from qwen_image21_scene_click import (
    IDENTITY,
    SEEDS,
    XY,
    arms_for,
    cases,
    features,
    fields,
    fixtures,
    load_prior,
    log_rows,
    observations,
    peak,
    predict,
    read_arrays,
    requests,
    rows_for,
    score,
    standardize,
    timing,
    training_views,
    transform,
    write,
)


class Torso(nn.Module):
    def __init__(self, dilation=3):
        super().__init__()
        self.start = nn.Conv2d(64, 16, 1)
        self.blocks = nn.ModuleList(
            [nn.Conv2d(16, 16, 3, padding=d, dilation=d) for d in (1, dilation)]
        )
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        h = F.relu(self.start(x))
        for block in self.blocks:
            h = F.relu(h + block(h))
        return self.head(h).flatten(1)


def geometry(subjects, train):
    # Lock the template to original training arms, even for the adaptation run.
    offsets = []
    for ident in train:
        for a in subjects[ident]["arms"]:
            if a["clear"]:
                dx, dy = np.subtract(a["shoulder"], subjects[ident]["body"])
                bend = a["elbow"][1] - (a["shoulder"][1] + a["palm"][1]) / 2
                offsets.append((abs(dx), dy, bend))
    return np.median(offsets, axis=0).astype("<f4")


def normalize(z):
    x = F.normalize(torch.from_numpy(z), dim=2, eps=1e-8) * 8
    return x.transpose(1, 2).reshape(-1, 64, 16, 16).contiguous()


def train(prior, student, previous, root, adapt, dilation):
    subjects, train_ids, _ = fixtures()
    labels = arms_for(subjects, train_ids, "train")
    z, views, labels, _ = training_views(prior, student, previous, labels, adapt)
    rows = rows_for(prior, adapt)
    if set(labels) & {r["id"].removesuffix("_flip") for r in rows}:
        raise ValueError("training and evaluation overlap")
    root.mkdir(parents=True, exist_ok=True)
    write(root / "requests.json", requests(rows))
    center = np.asarray(
        [
            transform(subjects[v["source"]]["body"], v["matrix"], v["mirror"])
            for v in views
        ],
        np.float32,
    )
    x = normalize(z)
    distance = torch.from_numpy((XY[None] - center[:, None]) ** 2).sum(2)
    y = torch.softmax(-distance / (2 * 9**2), dim=1)
    params = geometry(subjects, train_ids)
    print("views", len(z), "geometry", params, flush=True)
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = Torso(dilation)
        steps = 320
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, steps, eta_min=0.00015
        )
        for _ in range(steps):
            ids = torch.randint(len(x), (16,))
            loss = F.cross_entropy(model(x[ids]), y[ids])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
        weights = (
            nn.utils.parameters_to_vector(model.parameters())
            .detach()
            .numpy()
            .astype("<f4")
        )
        if not np.isfinite(weights).all():
            raise ValueError("nonfinite model")
        (root / f"torso-{seed}.qtb").write_bytes(
            f"QTB{dilation}".encode("ascii") + weights.tobytes() + params.tobytes()
        )
        print(seed, float(loss.detach()), flush=True)


def logits_for(root, x, seed, params, dilation):
    model = Torso(dilation).eval()
    raw = (root / f"torso-{seed}.qtb").read_bytes()
    if raw[:4] != f"QTB{dilation}".encode("ascii") or len(raw) != 4 + 4 * (
        3 + sum(p.numel() for p in model.parameters())
    ):
        raise ValueError("invalid torso weights")
    data = np.frombuffer(raw, "<f4", offset=4)
    if not np.array_equal(data[-3:], params) or not np.isfinite(data).all():
        raise ValueError("invalid template or weights")
    nn.utils.vector_to_parameters(
        torch.from_numpy(data[:-3].copy()), model.parameters()
    )
    return model(x).detach().numpy()


def anchor(logits):
    logits = np.asarray(logits, dtype=float)
    if logits.shape != (256,) or not np.isfinite(logits).all():
        raise ValueError("invalid torso logits")
    i = np.argmax(logits)
    mask = (abs(XY - XY[i]) <= 12).all(1)
    weights = np.exp(logits[mask] - logits[i])
    return (weights @ XY[mask]) / weights.sum()


def candidates(center, params):
    dx, dy, _ = params
    return np.clip(np.asarray(center) + [[-dx, dy], [dx, dy]], 0, 191)


def refine(clicks, old, shoulders, bend):
    pts = old.copy()
    if shoulders is not None:
        d2 = ((old[:, 1, None] - shoulders) ** 2).sum(2)
        pts[:, 1] = shoulders[d2.argmin(1)]
    midpoint = (np.asarray(clicks) + pts[:, 1]) * 0.5
    pts[:, 0] = np.clip(0.75 * (midpoint + [0, bend]) + 0.25 * old[:, 0], 0, 191)
    return pts


def statistics(rows, predictions):
    result = score(rows, predictions)
    center = [
        o
        for o in observations(rows, predictions)
        if not o["radius"] and not o["id"].endswith("_flip")
    ]
    dual = {o["id"] for o in center if o["dual"]}
    for key, joints in [
        ("both_shoulders", ["shoulder"]),
        ("both_chains", ["shoulder", "elbow"]),
    ]:
        result["center"][key] = sum(
            all(a[k] <= 12 for a in center if a["id"] == ident for k in joints)
            for ident in dual
        )
    for index in (0, 1):
        arm = [o for o in center if o["arm"] == index]
        result[f"arm{index}"] = dict(
            n=len(arm),
            elbow=sum(o["elbow"] <= 12 for o in arm),
            shoulder=sum(o["shoulder"] <= 12 for o in arm),
        )
    return result


def guided(queries, old, centers, params):
    return [
        refine(q["clicks"], p, candidates(c, params), params[2])
        for q, p, c in zip(queries, old, centers, strict=True)
    ]


def ambiguity(rows, old, new, centers):
    # Probe, never silently change, a side decision within half a token of the bisector.
    masked, count, caught, misses = [], 0, 0, 0
    for r, p, n, center in zip(rows, old, new, centers, strict=True):
        uncertain = abs(p[:, 1, 0] - center[0]) <= 6
        masked.append(np.where(uncertain[:, None, None], p, n))
        if r["id"].endswith("_flip"):
            continue
        for (arm, radius, _), flag, point in zip(
            cases(r["arms"]), uncertain, n, strict=True
        ):
            if radius:
                continue
            count += int(flag)
            if len(r["arms"]) == 2:
                other = next(a for a in r["arms"] if a["index"] != arm["index"])
                if np.linalg.norm(point[0] - arm["elbow"]) >= np.linalg.norm(
                    point[0] - other["elbow"]
                ):
                    misses += 1
                    caught += int(flag)
    return dict(
        flagged=count,
        selection_misses=misses,
        caught=caught,
        fallback=statistics(rows, masked)["center"],
    )


def body_scores(centers, truth, rows):
    err = np.linalg.norm(centers - truth, axis=1)
    original = np.array([not r["id"].endswith("_flip") for r in rows])
    return {
        name: dict(n=len(e), hits=int((e <= 12).sum()), median=float(np.median(e)))
        for name, e in (("original", err[original]), ("mirror", err[~original]))
    }


def ablations(rows, queries, old, new, params, truth, prior_centers):
    # All reference-derived variants are diagnostics only.
    elbow_only = [
        refine(q["clicks"], p, None, params[2])
        for p, q in zip(old, queries, strict=True)
    ]
    shoulder_only = [p.copy() for p in old]
    exact_shoulder = [p.copy() for p in old]
    for r, p, a, b in zip(rows, new, shoulder_only, exact_shoulder, strict=True):
        a[:, 1] = p[:, 1]
        b[:, 1] = [arm["shoulder"] for arm, _, _ in cases(r["arms"])]
    exact = [
        refine(q["clicks"], p, None, params[2])
        for p, q in zip(exact_shoulder, queries, strict=True)
    ]
    return {
        "elbow_only": elbow_only,
        "shoulder_only": shoulder_only,
        "previous_body": guided(queries, old, prior_centers, params),
        "center_of_frame": guided(queries, old, np.full_like(truth, 95.5), params),
        "reference_body": guided(queries, old, truth, params),
        "reference_shoulder": exact,
    }


def check_native(
    prior, root, source, rows, queries, truth, field, logits, params, expected, adapt
):
    ids = [r["id"] for r in rows]
    log = log_rows(root / "native.log")
    if [r["id"] for r in log] != ids:
        raise ValueError("wrong native partition")
    actual = read_arrays(root / "native", ids, ".field.f32", 6)
    raw = read_arrays(root / "native", ids, ".trunk.f32", 1)[:, :, 0]
    np.testing.assert_allclose(actual, field, rtol=0, atol=1e-5, equal_nan=False)
    np.testing.assert_allclose(raw, logits, rtol=0, atol=0.0001, equal_nan=False)
    if (
        actual.tobytes()
        != read_arrays(source / "native", ids, ".field.f32", 6).tobytes()
    ):
        raise ValueError("changed baseline field bytes")
    timing_keys = ("base_ms", "field_ms", "base_click_ms", "click_ms")
    actual_points = []
    max_error = 0
    for i, (r, q, n) in enumerate(zip(rows, queries, log, strict=True)):
        if any(np.shape(n[k]) != (30,) for k in timing_keys):
            raise ValueError("invalid timing count")
        c = anchor(raw[i])
        s = candidates(c, params)
        test = refine(q["clicks"], predict(actual[i], q["clicks"]), s, params[2])
        pts = np.asarray(n["points"])
        for a, b in ((n["anchor"], c), (n["shoulders"], s), (pts, test)):
            np.testing.assert_allclose(a, b, atol=1e-8, rtol=0, equal_nan=False)
        np.testing.assert_allclose(
            pts, expected[i], atol=0.0005, rtol=0, equal_nan=False
        )
        actual_points.append(pts)
        max_error = max(max_error, float(np.abs(pts - expected[i]).max()))
        r.update(
            body=truth[i].tolist(),
            anchor=n["anchor"],
            shoulders=n["shoulders"],
            field=actual[i].tolist(),
            bend=float(params[2]),
        )
    for a, b in zip(
        observations(rows, expected), observations(rows, actual_points), strict=True
    ):
        for key, limit in (
            ("elbow", 12),
            ("shoulder", 12),
            ("wrist", 6),
            ("midpoint", 6),
        ):
            if key in a and (a[key] <= limit) != (b[key] <= limit):
                raise ValueError("changed native decision")
        if a.get("selected") != b.get("selected"):
            raise ValueError("changed arm selection")
    (root / "frames").mkdir(exist_ok=True)
    for ident in ids:
        if not ident.endswith("_flip"):
            name = ident + ".png"
            shutil.copyfile(prior / "frames" / name, root / "frames" / name)
    write(root / "torso.json", dict(rows=rows, adapt=adapt))
    write(
        root / "center.json",
        [o for o in observations(rows, actual_points) if not o["radius"]],
    )
    return dict(
        clicks=sum(len(q["clicks"]) for q in queries),
        frames=len(rows),
        max_abs_position=max_error,
        max_abs_logit=float(abs(raw - logits).max()),
        **{k: timing([n[k] for n in log]) for k in timing_keys},
    )


def evaluate(prior, student, previous, root, adapt, verify, dilation):
    subjects, train_ids, _ = fixtures()
    params = geometry(subjects, train_ids)
    source = previous / "calibration" if adapt else previous
    rows = rows_for(prior, adapt)
    queries = requests(rows)
    if queries != json.loads(
        (root / "requests.json").read_text()
    ) or queries != json.loads((source / "requests.json").read_text()):
        raise ValueError("click partition changed")
    ids = [r["id"] for r in rows]
    truth = np.asarray(
        [
            transform(
                subjects[k.removesuffix("_flip")]["body"], IDENTITY, k.endswith("_flip")
            )
            for k in ids
        ]
    )
    z = read_arrays(prior / "vae", ids, ".latent.f32", 64)
    x = features(load_prior(student), z)
    prior_centers = np.stack(
        [peak(m) for m in standardize(x[:, 67].flatten(1).numpy())]
    )
    results = {
        "dilation": dilation,
        "previous_body": body_scores(prior_centers, truth, rows),
        "seeds": {},
    }
    for seed in SEEDS:
        field = fields(x, source, "field", seed)
        logits = logits_for(root, normalize(z), seed, params, dilation)
        centers = np.stack([anchor(m) for m in logits])
        old = [predict(f, q["clicks"]) for f, q in zip(field, queries, strict=True)]
        new = guided(queries, old, centers, params)
        record = dict(
            body=body_scores(centers, truth, rows),
            baseline=statistics(rows, old),
            guided=statistics(rows, new),
            ambiguity=ambiguity(rows, old, new, centers),
        )
        results["seeds"][seed] = record
        if seed == SEEDS[0]:
            results["controls"] = {
                k: statistics(rows, v)
                for k, v in ablations(
                    rows, queries, old, new, params, truth, prior_centers
                ).items()
            }
            if verify:
                results["native"] = check_native(
                    prior,
                    root,
                    source,
                    rows,
                    queries,
                    truth,
                    field,
                    logits,
                    params,
                    new,
                    adapt,
                )
        print(
            seed,
            record["body"]["original"],
            *(
                tuple(
                    record[k]["center"][key]
                    for key in (
                        "shoulder",
                        "elbow",
                        "joint",
                        "both_selected",
                        "both",
                        "both_shoulders",
                        "both_chains",
                    )
                )
                for k in ("baseline", "guided")
            ),
            flush=True,
        )
    write(root / ("verified.json" if verify else "metrics.json"), results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("prior", "student", "previous", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("action", choices=["train", "evaluate", "verify"])
    parser.add_argument("--adapt", action="store_true")
    parser.add_argument("--dilation", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = args.output / "calibration" if args.adapt else args.output
    if args.action == "train":
        train(args.prior, args.student, args.previous, root, args.adapt, args.dilation)
    else:
        evaluate(
            args.prior,
            args.student,
            args.previous,
            root,
            args.adapt,
            args.action == "verify",
            args.dilation,
        )
