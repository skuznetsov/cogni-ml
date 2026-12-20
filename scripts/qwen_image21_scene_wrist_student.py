"""Evaluate a small CPU-only wrist student with leave-one-angle-out folds."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image


SHAPE = (16, 16, 64)


def local_path(root, name):
    if not isinstance(name, str) or Path(name).is_absolute():
        raise ValueError("Expected relative path")
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Path outside output directory")
    return path


def latent(path):
    data = np.fromfile(path, dtype="<f4")
    if (
        path.stat().st_size != np.prod(SHAPE) * 4
        or data.size != np.prod(SHAPE)
        or not np.isfinite(data).all()
    ):
        raise ValueError(f"Invalid latent: {path}")
    return data.reshape(SHAPE)


def latent_mask(path):
    with Image.open(path) as image:
        if image.size != (256, 256) or image.mode != "L":
            raise ValueError(f"Expected 256px L mask: {path}")
        pixels = np.asarray(image) > 0
    mask = pixels.reshape(16, 16, 16, 16).any(axis=(1, 3))
    if not mask.any():
        raise ValueError(f"Empty mask: {path}")
    return mask


def load_cases(root):
    records = {}
    for line in (root / "runs.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("mode") != "clamp" or row.get("steps") not in (1, 4):
            continue
        angle, sigma, steps = row["angle"], float(row["sigma"]), row["steps"]
        if (
            not np.isfinite(sigma)
            or sigma <= 0
            or str(angle) not in ("45", "90", "120")
        ):
            raise ValueError("Expected angles 45, 90, 120 and positive sigma")
        key = (str(angle), sigma, steps)
        if key in records:
            raise ValueError(f"Duplicate run: {key}")
        records[key] = row
    angles = sorted({k[0] for k in records}, key=int)
    sigmas = sorted({k[1] for k in records})
    if len(angles) != 3 or len(sigmas) != 2:
        raise ValueError("Expected three angles and two sigmas")
    cases = {}
    for angle in angles:
        reference = latent(root / angle / "reference.f32")
        noise = latent(root / angle / "noise.f32")
        for sigma in sigmas:
            try:
                one, four = (records[angle, sigma, steps] for steps in (1, 4))
            except KeyError as exc:
                raise ValueError(f"Missing clamp run: {exc}") from exc
            mask = latent_mask(local_path(root, four["mask"]))
            if not np.array_equal(mask, latent_mask(local_path(root, one["mask"]))):
                raise ValueError("One-step and four-step masks differ")
            cases[angle, sigma] = dict(
                reference=reference,
                noise=noise,
                mask=mask,
                one=latent(local_path(root, one["latent"])),
                four=latent(local_path(root, four["latent"])),
            )
    return angles, sigmas, cases


def features(reference, noise, sigma):
    """Shared per-token features with four-neighbor context and noise scaling."""
    x = np.concatenate((reference, noise, noise * sigma), axis=2)
    p = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode="edge")
    neighbors = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) * 0.25
    return np.concatenate(
        (x, neighbors, np.full((*x.shape[:2], 1), sigma, np.float32)), axis=2
    )


class Ridge:
    """Linear ridge or fixed random tanh features followed by ridge regression."""

    def __init__(self, nonlinear=False, penalty=10.0):
        self.nonlinear = nonlinear
        self.penalty = penalty

    def transform(self, x):
        x = (x - self.mean) / self.scale
        if self.nonlinear:
            return np.concatenate((x, np.tanh(x @ self.projection)), axis=1)
        return x

    def fit(self, x, y):
        self.mean = x.mean(axis=0)
        self.scale = np.maximum(x.std(axis=0), 0.1)
        if self.nonlinear:
            rng = np.random.default_rng(42)
            self.projection = (
                rng.standard_normal((x.shape[1], 32)) / np.sqrt(x.shape[1])
            ).astype(np.float32)
        z = self.transform(x).astype(np.float64)
        self.z_mean = z.mean(axis=0)
        self.y_mean = y.astype(np.float64).mean(axis=0)
        z = z - self.z_mean
        y = y.astype(np.float64) - self.y_mean
        if len(z) < z.shape[1]:
            self.weights = z.T @ np.linalg.solve(
                z @ z.T + self.penalty * np.eye(len(z)), y
            )
        else:
            self.weights = np.linalg.solve(
                z.T @ z + self.penalty * np.eye(z.shape[1]), z.T @ y
            )
        return self

    def predict(self, x):
        return ((self.transform(x) - self.z_mean) @ self.weights + self.y_mean).astype(
            np.float32
        )


def metrics(prediction, target):
    p, t = prediction.astype(np.float64).ravel(), target.astype(np.float64).ravel()
    denominator = np.linalg.norm(p) * np.linalg.norm(t)
    return dict(
        rmse=float(np.sqrt(np.mean((p - t) ** 2))),
        cosine=float(np.dot(p, t) / denominator) if denominator else None,
    )


def evaluate(root):
    root = Path(root).resolve()
    angles, sigmas, cases = load_cases(root)
    rows = []
    predictions = []
    for held_out in angles:
        train = [
            (sigma, cases[a, sigma])
            for a in angles
            if a != held_out
            for sigma in sigmas
        ]
        x = np.concatenate(
            [features(c["reference"], c["noise"], s)[c["mask"]] for s, c in train]
        )
        y = np.concatenate([(c["four"] - c["reference"])[c["mask"]] for _, c in train])
        linear = Ridge().fit(x, y)
        student = Ridge(nonlinear=True).fit(x, y)
        for sigma in sigmas:
            c = cases[held_out, sigma]
            mask, ref = c["mask"], c["reference"]
            target = (c["four"] - ref)[mask]
            samples = []
            for _ in range(32):
                start = time.perf_counter_ns()
                fx = features(ref, c["noise"], sigma)[mask]
                delta = student.predict(fx)
                output = ref.copy()
                output[mask] += delta
                samples.append((time.perf_counter_ns() - start) / 1e6)
            elapsed = float(np.median(samples[1:]))
            linear_delta = linear.predict(fx)
            predictions.append((held_out, sigma, output))
            rows.append(
                dict(
                    angle=held_out,
                    sigma=sigma,
                    masked_tokens=int(mask.sum()),
                    zero=metrics(np.zeros_like(target), target),
                    one_step=metrics((c["one"] - ref)[mask], target),
                    linear=metrics(linear_delta, target),
                    student=metrics(delta, target),
                    student_inference_ms=elapsed,
                )
            )
    out = root / "student"
    out.mkdir(exist_ok=True)
    for angle, sigma, output in predictions:
        label = f"s{round(sigma * 100):02d}"
        folder = out / angle
        folder.mkdir(exist_ok=True)
        output.astype("<f4").tofile(folder / f"{label}.f32")
    report = dict(
        method="Leave-one-angle-out; delta relative to source reference; fixed random tanh features plus ridge",
        penalty=10.0,
        random_features=32,
        warm_repeats=31,
        rows=rows,
    )
    (out / "score.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    evaluate(args.out)


if __name__ == "__main__":
    main()
