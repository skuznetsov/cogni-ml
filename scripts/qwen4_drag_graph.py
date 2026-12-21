"""Graph-conditioned drag readout on a frozen 32 x 32 visual token grid."""

import torch
from torch import nn
from torch.nn import functional as F

from qwen4_drag_field import MotionField, block


def exchange(nodes, probability):
    """Symmetric neighbor differences. Each undirected edge is stored once."""
    dx = (nodes[..., 1:] - nodes[..., :-1]) * probability[:, 0:1, :, :-1]
    dy = (nodes[:, :, 1:] - nodes[:, :, :-1]) * probability[:, 1:2, :-1]
    return (
        F.pad(dx, (0, 1))
        - F.pad(dx, (1, 0))
        + F.pad(dy, (0, 0, 0, 1))
        - F.pad(dy, (0, 0, 1, 0))
    ) * 0.25


class GraphField(MotionField):
    """Local part graph and a learned complete graph of 8 x 8 supernodes."""

    def __init__(self):
        super().__init__()
        self.stem = block(28, 24)
        self.edge_head = nn.Conv2d(24, 2, 3, padding=1)
        self.local = nn.Conv2d(48, 24, 1)
        self.qkv = nn.Conv2d(48, 3 * 24, 1)
        self.mix = nn.Conv2d(24, 48, 1)

    def encode(self, features):
        nodes = self.stem(features)
        return features, self.edge_head(nodes)

    def response(self, features, point, mode="graph"):
        return self.raw(self.encode(features), point, mode)

    def raw(self, cache, point, mode="graph"):
        features, edges = cache
        offset = (self.grid - point[:, :, None, None]) / 128
        seed = torch.exp(-64 * offset.square().sum(1, keepdim=True))
        visual = F.normalize(features[:, :24], dim=1, eps=1e-6)
        query = F.normalize((visual * seed).sum((2, 3), keepdim=True), dim=1, eps=1e-6)
        similarity = (visual * query).sum(1, keepdim=True)
        a = self.full(torch.cat((features, offset, seed, similarity), dim=1))
        if mode == "self":
            msg = torch.zeros_like(a)
        elif mode in ("graph", "uniform"):
            prob = edges.sigmoid() if mode == "graph" else torch.ones_like(edges)
            msg = exchange(a, prob)
        else:
            raise ValueError(mode)
        a = a + self.local(torch.cat((a, msg), 1))
        b = self.half_res(F.avg_pool2d(a, 2))
        c = self.low(F.avg_pool2d(b, 2))
        q, k, v = self.qkv(c).flatten(2).chunk(3, dim=1)
        if mode != "self":
            affinity = torch.bmm(q.transpose(1, 2), k) * (24**-0.5)
            v = torch.bmm(v, affinity.softmax(-1).transpose(1, 2))
        c = c + self.mix(v.reshape(-1, 24, 8, 8))
        d = self.up_half(torch.cat((F.interpolate(c, scale_factor=2), b), dim=1))
        e = self.up_full(torch.cat((F.interpolate(d, scale_factor=2), a), dim=1))
        out = self.out(e)
        logits = out[:, 0]
        coeff = out[:, 1:].reshape(-1, 5, 2, 32, 32) + self.translation
        return coeff, logits

    def click(self, cache, point, mode="graph"):
        coeff, logits = self.raw(cache, point, mode)
        return coeff * logits.sigmoid()[:, None, None], logits

    def forward(self, features, point, mode="graph"):
        cache = self.encode(features)
        return *self.click(cache, point, mode), cache[1]


def edge_loss(logits, label, cut):
    """Balance true joins, object boundaries and rarer mobile-to-mobile cuts."""

    def region(term, mask):
        mask = mask.to(logits.dtype)
        return (term * mask).sum((1, 2, 3)) / mask.sum((1, 2, 3)).clamp_min(1)

    negative = F.softplus(logits)
    return (
        region(F.softplus(-logits), label == 1)
        + region(negative, label == 0)
        + 0.5 * region(negative, cut)
    ).mean()
