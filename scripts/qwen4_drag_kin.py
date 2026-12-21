"""Click-conditioned planar joint graph on frozen Qwen 4 Vision tokens."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from qwen4_drag_field import block
from qwen4_drag_graph import exchange

_AXIS = np.arange(32, dtype=np.float32) * 16 + 7.5
_XY = np.stack(np.meshgrid(_AXIS, _AXIS), -1)
# Hinge pivot, unordered rail limits, carriage, arm base, elbow, tip.
ACTIVE = np.array(
    [[0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], [0, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1]],
    np.float32,
)


def joint_targets(joints):
    delta = _XY - joints[:, :, None, None, :]
    scores = np.exp(-np.sum(delta**2, -1) / (2 * 10.0**2))
    a, b, c = (scores / scores.sum((-1, -2), keepdims=True)).transpose(1, 0, 2, 3)
    return np.stack((a, (a + b) * 0.5, c, a, b, c), 1).astype(np.float32)


def decode_joints(kind, heat):
    """Read source-pixel centers from spatial probabilities without part labels."""
    out = np.zeros((3, 2), np.float32)
    if kind == 0:
        return out
    active = np.asarray(heat)[ACTIVE[kind] > 0].reshape(-1, 1024).astype(np.float64)
    xy = _XY.reshape(-1, 2)
    mass = active.sum(1, keepdims=True)
    means = active @ xy / np.maximum(mass, 1.0e-12)
    if kind != 2:
        out[: len(means)] = means
    else:
        # Split the two equally weighted modes on the principal axis. The
        # solver is invariant to eigenvector sign and endpoint permutation.
        centered = xy - means[0]
        axis = np.linalg.eigh((centered.T * active[0]) @ centered)[1][:, -1]
        positive = (centered @ axis) > 0
        for k, mask in enumerate((positive, ~positive)):
            w = active[0] * mask
            out[k] = w @ xy / w.sum() if w.sum() > 1.0e-12 else means[0]
        out[2] = means[1]
    return out


class JointGraph(nn.Module):
    """Infer one mechanism per click and soft ownership for two moving links."""

    def __init__(self):
        super().__init__()
        self.register_buffer(
            "grid", torch.from_numpy(_XY.transpose(2, 0, 1).copy())[None]
        )
        self.register_buffer("translation", torch.eye(5, 2)[None, :, :, None, None])
        self.stem = block(56, 24)
        self.edges = nn.Conv2d(24, 2, 3, padding=1)
        self.full = block(28, 32)
        self.local = nn.Conv2d(64, 32, 1)
        self.mid = block(32, 40)
        self.low = nn.Sequential(block(40, 64), block(64, 64))
        self.qkv = nn.Conv2d(64, 96, 1)
        self.mix = nn.Conv2d(32, 64, 1)
        self.classify = nn.Linear(64, 4)
        self.up = block(104, 40)
        self.decode = block(72, 32)
        self.head = nn.Conv2d(32, 19, 1)

    def encode(self, x):
        nodes = self.stem(x)
        return nodes, self.edges(nodes), F.normalize(x[:, :24], dim=1, eps=1e-6)

    def click(self, cache, point, mode="graph"):
        if mode not in ("graph", "self"):
            raise ValueError(mode)
        nodes, edges, visual = cache
        offset = (self.grid - point[:, :, None, None]) / 128
        seed = torch.exp(-64 * offset.square().sum(1, keepdim=True))
        query = F.normalize((visual * seed).sum((2, 3), keepdim=True), dim=1, eps=1e-6)
        similarity = (visual * query).sum(1, keepdim=True)
        a = self.full(torch.cat((nodes, offset, seed, similarity), 1))
        message = (
            exchange(a, edges.sigmoid()) if mode == "graph" else torch.zeros_like(a)
        )
        a = a + self.local(torch.cat((a, message), 1))
        b = self.mid(F.avg_pool2d(a, 2))
        c = self.low(F.avg_pool2d(b, 2))
        q, k, v = self.qkv(c).flatten(2).chunk(3, dim=1)
        if mode == "graph":
            affinity = torch.bmm(q.transpose(1, 2), k) * (32**-0.5)
            v = torch.bmm(v, affinity.softmax(-1).transpose(1, 2))
        c = c + self.mix(v.reshape(-1, 32, 8, 8))
        kind = self.classify(c.mean((2, 3)))
        d = self.up(torch.cat((F.interpolate(c, scale_factor=2), b), 1))
        e = self.decode(torch.cat((F.interpolate(d, scale_factor=2), a), 1))
        out = self.head(e)
        return kind, out[:, :3], out[:, 3:9], out[:, 9:]

    def direct(self, masks, raw):
        gate = masks.softmax(1)[:, 1:].sum(1)
        coeff = raw.reshape(-1, 5, 2, 32, 32) + self.translation
        return coeff * gate[:, None, None]


def readout(outputs):
    """Detach a single click or a batch. Only predictions cross this boundary."""
    kind, mask, heat, _ = outputs
    return (
        kind.softmax(1).cpu().numpy(),
        mask.softmax(1)[:, 1:].cpu().numpy(),
        heat.flatten(2).softmax(-1).reshape_as(heat).cpu().numpy(),
    )


class BoundDrag:
    """Cache a single inferred constraint across pointer moves on one source."""

    def __init__(self, outputs, point):
        probs, weights, heat = readout(outputs)
        if len(probs) != 1 or point.shape != (1, 2):
            raise ValueError("bind exactly one source and click")
        self.kind = int(probs[0].argmax())
        self.probabilities = probs[0]
        self.joints = decode_joints(self.kind, heat[0])
        self.weights = weights[0]
        self.point = point[0].cpu().numpy().copy()

    def move(self, delta):
        from qwen4_drag_kin_solver import solve

        return solve(self.kind, self.joints, self.weights, self.point, delta)
