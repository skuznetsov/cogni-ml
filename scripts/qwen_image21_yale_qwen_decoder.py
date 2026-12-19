"""Frozen, differentiable MLX implementation of the Qwen Image 2.1 image VAE.

Inputs are normalized DiT tokens in NHWC order. Outputs are unit-range RGBA
coordinates without clipping, preserving gradients at the model boundaries.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import mlx.core as mx


class Decoder:
    def __init__(self, weights: Path, *, dtype=mx.float32):
        root = Path(weights) / "vae"
        config = json.loads((root / "config.json").read_text())
        expected = {
            "_class_name": "AutoencoderKLQwenImage21",
            "z_dim": 64, "out_channels": 4, "scale_factor_spatial": 16,
            "decoder_base_dim": 144, "is_residual": True,
            "num_res_blocks": 2, "dim_mult": [1, 2, 4, 8, 8],
            "temperal_downsample": [False, True, True, True],
        }
        for key, value in expected.items():
            if config.get(key) != value:
                raise ValueError(f"Unsupported VAE config: {key}")
        means, stds = config["latents_mean"], config["latents_std"]
        if len(means) != 64 or len(stds) != 64 or not all(map(math.isfinite, means)) or not all(math.isfinite(s) and s > 0 for s in stds):
            raise ValueError("Invalid latent statistics")
        self.mean = mx.array(means)
        self.std = mx.array(stds)
        self.dtype = dtype
        raw = mx.load(str(root / "diffusion_pytorch_model.safetensors"))
        # Conv2d uses OHWI; discard encoder and temporal convolutions, which
        # cannot participate in the single image decode.
        self.w = {}
        for key, value in raw.items():
            if not (key.startswith("decoder.") or key.startswith("post_quant_conv.")):
                continue
            if ".time_conv." in key:
                continue
            if key.endswith(".weight"):
                if value.ndim != 4:
                    raise ValueError(f"Unexpected convolution shape: {key}")
                value = value.transpose(0, 2, 3, 1).astype(dtype)
            elif key.endswith(".bias"):
                value = value.astype(dtype)
            elif key.endswith(".gamma"):
                value = value.reshape(-1).astype(mx.float32)
            self.w[key] = value
        mx.eval(self.w, self.mean, self.std)

    def conv(self, x, name):
        w, b = self.w[name + ".weight"], self.w[name + ".bias"]
        return (mx.conv2d(x.astype(self.dtype), w, padding=w.shape[1] // 2) + b).astype(mx.float32)

    def norm(self, x, name):
        # QwenImage21RMS_norm uses F.normalize over channels and sqrt(C).
        gamma = self.w[name + ".gamma"]
        norm = mx.maximum(mx.sqrt(mx.sum(x * x, axis=-1, keepdims=True)), 1e-12)
        return (x / norm) * math.sqrt(x.shape[-1]) * gamma

    @staticmethod
    def silu(x):
        return x * mx.sigmoid(x)

    def res(self, x, name):
        shortcut = self.conv(x, name + ".conv_shortcut") if name + ".conv_shortcut.weight" in self.w else x
        h = self.conv(self.silu(self.norm(x, name + ".norm1")), name + ".conv1")
        h = self.conv(self.silu(self.norm(h, name + ".norm2")), name + ".conv2")
        return shortcut + h

    def attention(self, x, name):
        b, h, w, c = x.shape
        qkv = self.conv(self.norm(x, name + ".norm"), name + ".to_qkv")
        q, k, v = [t.reshape(b, h * w, c) for t in mx.split(qkv, 3, axis=-1)]
        scores = (q @ k.transpose(0, 2, 1)) * (c ** -0.5)
        y = (mx.softmax(scores, axis=-1) @ v).reshape(b, h, w, c)
        return x + self.conv(y, name + ".proj")

    @staticmethod
    def duplicate(x, channels, temporal):
        b, h, w, c = x.shape
        repeats = channels * temporal * 4 // c
        expanded = mx.repeat(x, repeats, axis=-1)
        expanded = expanded.reshape(b, h, w, channels, temporal, 2, 2)
        expanded = expanded[:, :, :, :, temporal - 1, :, :]
        return expanded.transpose(0, 1, 4, 2, 5, 3).reshape(b, h * 2, w * 2, channels)

    def __call__(self, z, *, return_features=False, return_pyramid=False):
        if return_features and return_pyramid:
            raise ValueError("Choose either return_features or return_pyramid")
        if z.ndim != 4 or z.shape[-1] != 64:
            raise ValueError("Expected NHWC latent with 64 channels")
        x = self.conv(z.astype(mx.float32) * self.std + self.mean, "post_quant_conv")
        x = self.conv(x, "decoder.conv_in")
        x = self.res(x, "decoder.mid_block.resnets.0")
        x = self.attention(x, "decoder.mid_block.attentions.0")
        x = self.res(x, "decoder.mid_block.resnets.1")
        for i, channels in enumerate((1152, 1152, 576, 288, 144)):
            name = f"decoder.up_blocks.{i}"
            incoming = x
            for j in range(3):
                x = self.res(x, f"{name}.resnets.{j}")
            if i == 3 and return_pyramid:
                half = x
            if i < 4:
                x = mx.repeat(mx.repeat(x, 2, axis=1), 2, axis=2)
                x = self.conv(x, name + ".upsampler.resample.1")
                x = x + self.duplicate(incoming, channels, 2 if i < 3 else 1)
        features = self.silu(self.norm(x, "decoder.norm_out"))
        x = self.conv(features, "decoder.conv_out")
        image = x * 0.5 + 0.5
        if return_pyramid:
            return image, (half, features)
        return (image, features) if return_features else image
