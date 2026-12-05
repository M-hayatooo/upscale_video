"""SRVGGNetCompact, the compact VGG-style super-resolution network (inference only).

Used by Real-ESRGAN's realesr-general / animevideo models and by community "Compact"
models such as Ani4K v2 Compact. Adapted from Real-ESRGAN
(https://github.com/xinntao/Real-ESRGAN, realesrgan/archs/srvgg_arch.py,
Copyright (c) 2021, Xintao Wang, BSD 3-Clause License). See licenses/.

Changes from the original: the BasicSR registry decorator and unused attributes
were removed, and compact_config() infers the constructor arguments from weights.
Module and parameter names are unchanged, so Compact .pth files load with strict=True.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _activation(act_type: str, num_feat: int) -> nn.Module:
    if act_type == "prelu":
        return nn.PReLU(num_parameters=num_feat)
    if act_type == "relu":
        return nn.ReLU(inplace=True)
    if act_type == "leakyrelu":
        return nn.LeakyReLU(negative_slope=0.1, inplace=True)
    raise ValueError(f"unknown activation {act_type!r}")


class SRVGGNetCompact(nn.Module):
    """Plain conv stack at the input resolution, pixel-shuffled at the end, plus a
    nearest-neighbour upscaled copy of the input (the network learns the residual)."""

    def __init__(
        self, num_in_ch: int = 3, num_out_ch: int = 3, num_feat: int = 64,
        num_conv: int = 16, upscale: int = 4, act_type: str = "prelu",
    ):
        super().__init__()
        self.upscale = upscale
        self.body = nn.ModuleList([nn.Conv2d(num_in_ch, num_feat, 3, 1, 1), _activation(act_type, num_feat)])
        for _ in range(num_conv):
            self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
            self.body.append(_activation(act_type, num_feat))
        self.body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        for layer in self.body:
            out = layer(out)
        out = self.upsampler(out)
        out += F.interpolate(x, scale_factor=self.upscale, mode="nearest")
        return out


def compact_config(state: dict) -> dict:
    """Recover SRVGGNetCompact constructor arguments from a state dict."""
    conv_ids = sorted(
        int(key.split(".")[1]) for key, value in state.items()
        if key.startswith("body.") and key.endswith(".weight") and value.ndim == 4
    )
    first, last = state[f"body.{conv_ids[0]}.weight"], state[f"body.{conv_ids[-1]}.weight"]
    num_in_ch, num_feat = first.shape[1], first.shape[0]
    upscale_sq = last.shape[0] // num_in_ch
    upscale = round(upscale_sq ** 0.5)
    if upscale * upscale * num_in_ch != last.shape[0]:
        raise ValueError(f"cannot infer the scale from a last conv with {last.shape[0]} channels")
    # Activations between convs: PReLU has weights; ReLU / LeakyReLU have none
    # (LeakyReLU vs ReLU cannot be told apart from weights; Real-ESRGAN uses PReLU).
    act_type = "prelu" if f"body.{conv_ids[0] + 1}.weight" in state else "relu"
    return dict(
        num_in_ch=num_in_ch, num_out_ch=num_in_ch, num_feat=num_feat,
        num_conv=len(conv_ids) - 2, upscale=upscale, act_type=act_type,
    )
