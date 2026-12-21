"""One class-free response model for 512 px frames with cached block-5 features."""

import torch
from torch import nn
from torch.nn import functional as F


def block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(),
    )


def drag_field(coeff, drag):
    """Evaluate cached response coefficients at arbitrary drags (pixels, xy)."""
    a, b = (drag / 64).unbind(-1)
    weights = torch.stack((a, b, a * a, a * b, b * b), dim=-1)
    return torch.bmm(weights, coeff.flatten(2)).reshape(len(coeff), -1, 2, 32, 32) * 64


class MotionField(nn.Module):
    """Predict local first- and second-order displacement coefficients per click."""

    def __init__(self):
        super().__init__()
        grid = torch.arange(32, dtype=torch.float32) * 16 + 7.5
        self.register_buffer(
            "grid", torch.stack(torch.meshgrid(grid, grid, indexing="xy"))[None]
        )
        self.register_buffer("translation", torch.eye(5, 2)[None, :, :, None, None])
        self.full = block(32, 24)
        self.half_res = block(24, 32)
        self.low = nn.Sequential(block(32, 48), block(48, 48))
        self.up_half = block(48 + 32, 32)
        self.up_full = block(32 + 24, 24)
        self.out = nn.Conv2d(24, 11, 1)

    def response(self, features, point):
        # The click, photometric representation and geometry are the only inputs.
        offset = (self.grid - point[:, :, None, None]) / 128
        seed = torch.exp(-64 * (offset * offset).sum(1, keepdim=True))
        visual = F.normalize(features[:, :24], dim=1, eps=1e-6)
        query = F.normalize((visual * seed).sum((2, 3), keepdim=True), dim=1, eps=1e-6)
        similarity = (visual * query).sum(1, keepdim=True)
        deep = torch.cat((features, offset, seed, similarity), dim=1)
        a = self.full(deep)
        b = self.half_res(F.avg_pool2d(a, 2))
        c = self.low(F.avg_pool2d(b, 2))
        d = self.up_half(torch.cat((F.interpolate(c, scale_factor=2), b), dim=1))
        e = self.up_full(torch.cat((F.interpolate(d, scale_factor=2), a), dim=1))
        output = self.out(e)
        logits = output[:, 0]
        coeff = output[:, 1:].reshape(-1, 5, 2, 32, 32) + self.translation
        return coeff, logits

    def forward(self, features, point):
        coeff, logits = self.response(features, point)
        return coeff * logits.sigmoid()[:, None, None], logits


def masked_mean(value, mask):
    return (value * mask).sum((-2, -1)) / mask.sum((-2, -1)).clamp_min(1)


def objective(prediction, logits, flow, obj, anchor):
    """Balance regions separately so the stationary background cannot win."""
    mobile = obj - anchor
    error = ((prediction - flow) / 64).square().sum(2).mean(1)
    flow_loss = (
        masked_mean(error, mobile)
        + 2 * masked_mean(error, anchor)
        + 3 * masked_mean(error, 1 - obj)
    )
    assign = F.binary_cross_entropy_with_logits(logits, mobile, reduction="none")
    mask_loss = masked_mean(assign, mobile) + 2 * masked_mean(assign, 1 - mobile)
    return (flow_loss + 0.12 * mask_loss).mean()
