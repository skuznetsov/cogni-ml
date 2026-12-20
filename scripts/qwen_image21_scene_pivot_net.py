"""Source-only cuff localization in a registered, arm-aligned frame."""

import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import torch
from torch import nn

from qwen_image21_scene_draft import CUFFS, View

SIZE = 48
TRAIN_IDS = tuple(f"ninja21_{i:03}" for i in CUFFS[21])


def frame(view):
    """Map canonical pixel offsets to global coordinates; reflect left arms."""
    arm = 2 * (np.asarray(view.palm) - np.asarray(view.guess))
    length = np.linalg.norm(arm)
    if not np.isfinite(length) or length < 1 or view.side not in (-1, 1):
        raise ValueError("invalid arm registration")
    direction = arm / length
    normal = np.array([-direction[1], direction[0]]) * view.side
    return np.stack((direction, normal), axis=1).astype(np.float32) * (length / 32)


def source(view):
    """Sample source masks and normalized PCs in the canonical frame."""
    yy, xx = np.indices((SIZE, SIZE), dtype=np.float32)
    offsets = np.stack((xx - (SIZE - 1) / 2, yy - (SIZE - 1) / 2), axis=-1)
    points = offsets @ frame(view).T + view.guess
    xy = points.transpose(2, 0, 1)
    mask = ndi.map_coordinates(view.mask.astype(np.float32), xy[::-1], order=1)
    # Features are stored on the 64x64 registered source patch.
    local = xy - (np.asarray(view.center) - 32)[:, None, None]
    features = [
        ndi.map_coordinates(view.features[..., k], local[::-1], order=1) * mask
        for k in range(view.features.shape[-1])
    ]
    return np.stack(
        [mask, *features, xx / (SIZE - 1) * 2 - 1, yy / (SIZE - 1) * 2 - 1]
    ).astype(np.float32)


class PivotNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(7, 16, 5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(16, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 1, 1),
        )

    def forward(self, x):
        return self.net(x).flatten(1)


def coordinates():
    # Strided convolution centers are input pixels 0, 2, ..., 46.
    y, x = np.indices((SIZE // 2, SIZE // 2), dtype=np.float32)
    return np.stack((x * 2, y * 2), axis=-1) - (SIZE - 1) / 2


def locate(model, view):
    """Return a global source pivot. No angle or annotation is consumed."""
    with torch.inference_mode():
        logits = model(torch.from_numpy(source(view))[None])
        weights = logits.softmax(dim=-1).cpu().numpy()[0]
    offset = weights @ coordinates().reshape(-1, 2)
    point = np.asarray(view.guess + frame(view) @ offset, dtype=np.float32)
    if point.shape != (2,) or not np.isfinite(point).all():
        raise ValueError("invalid predicted pivot")
    return point


def training_views(cache: Path, ids=TRAIN_IDS):
    """Reject nontraining IDs before opening any annotation or feature file."""
    ids = tuple(ids)
    if not ids or not set(ids).issubset(TRAIN_IDS):
        raise ValueError("held-out or unknown training view")
    path = (
        Path(__file__).resolve().parents[1]
        / "spec/fixtures/qwen_image21_scene_arms.json"
    )
    labels = json.loads(path.read_text())
    for ident in ids:
        index = int(ident.rsplit("_", 1)[1])
        rig = labels[ident]["arms"][1]
        if not rig["clear"]:
            raise ValueError("unclear training view")
        yield (
            View(cache, ident, rig["elbow"], rig["palm"]),
            np.asarray(CUFFS[21][index], np.float32),
        )


def fit_pivot(cache: Path, seed: int):
    """Fit on seven source views with randomized affine perturbations."""
    rng = np.random.default_rng(seed)
    samples = []
    targets = []
    base_grid = np.moveaxis(np.indices((SIZE, SIZE), dtype=np.float32), 0, -1)[
        ..., ::-1
    ]
    center = np.float32((SIZE - 1) / 2)
    for view, pivot in training_views(cache):
        image = source(view)
        target = np.linalg.solve(frame(view), pivot - view.guess)
        for j in range(32):
            angle = 0 if j == 0 else rng.uniform(-0.25, 0.25)
            scale = 1 if j == 0 else rng.uniform(0.85, 1.15)
            shift = np.zeros(2, np.float32) if j == 0 else rng.uniform(-3, 3, 2)
            c, s = np.cos(angle), np.sin(angle)
            transform = np.float32([[c, -s], [s, c]]) * scale
            # Warp source channels; regenerate coordinate channels in the new frame.
            old = (base_grid - center - shift) @ np.linalg.inv(transform).T + center
            warped = np.stack(
                [
                    ndi.map_coordinates(channel, old.transpose(2, 0, 1)[::-1], order=1)
                    for channel in image[:5]
                ]
            )
            coords = (base_grid - center).transpose(2, 0, 1) / center
            samples.append(np.concatenate((warped, coords)))
            targets.append(transform @ target + shift)
    x = torch.from_numpy(np.asarray(samples, np.float32))
    target = np.asarray(targets, np.float32)
    dist = ((coordinates()[None] - target[:, None, None]) ** 2).sum(-1)
    heat = np.exp(-dist.reshape(len(target), -1) / (2 * 1.8**2))
    heat /= heat.sum(axis=1, keepdims=True)
    y = torch.from_numpy(heat)
    # fork_rng prevents fitting from changing the caller's CPU RNG.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = PivotNet()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
        for _ in range(60):
            order = rng.permutation(len(x))
            for indices in np.array_split(order, 8):
                optimizer.zero_grad()
                logits = model(x[indices])
                loss = -(y[indices] * logits.log_softmax(dim=-1)).sum(dim=-1).mean()
                loss.backward()
                optimizer.step()
    return model.eval()
