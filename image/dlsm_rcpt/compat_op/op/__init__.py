"""Native PyTorch replacements for DLSM's legacy CUDA operators.

The upstream 2020-era extensions do not compile against current PyTorch/CUDA.
NCSN++ only uses upfirdn2d here; this is the algebraically identical native
fallback already shipped in the official source. Activation definitions are
included solely for import compatibility.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def fused_leaky_relu(
    input: torch.Tensor,
    bias: torch.Tensor | None = None,
    negative_slope: float = 0.2,
    scale: float = math.sqrt(2.0),
) -> torch.Tensor:
    if bias is not None:
        shape = [1, -1] + [1] * (input.ndim - 2)
        input = input + bias.reshape(shape)
    return F.leaky_relu(input, negative_slope=negative_slope) * scale


class FusedLeakyReLU(nn.Module):
    def __init__(
        self,
        channel: int,
        negative_slope: float = 0.2,
        scale: float = math.sqrt(2.0),
    ):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(channel))
        self.negative_slope = negative_slope
        self.scale = scale

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return fused_leaky_relu(input, self.bias, self.negative_slope, self.scale)


def upfirdn2d(
    input: torch.Tensor,
    kernel: torch.Tensor,
    up: int = 1,
    down: int = 1,
    pad: tuple[int, int] = (0, 0),
) -> torch.Tensor:
    """Native differentiable implementation copied from upstream's CPU path."""
    _, channel, in_h, in_w = input.shape
    input = input.reshape(-1, in_h, in_w, 1)
    _, in_h, in_w, minor = input.shape
    kernel_h, kernel_w = kernel.shape
    out = input.view(-1, in_h, 1, in_w, 1, minor)
    out = F.pad(out, [0, 0, 0, up - 1, 0, 0, 0, up - 1])
    out = out.view(-1, in_h * up, in_w * up, minor)
    pad_x0 = pad_y0 = pad[0]
    pad_x1 = pad_y1 = pad[1]
    out = F.pad(
        out,
        [0, 0, max(pad_x0, 0), max(pad_x1, 0),
         max(pad_y0, 0), max(pad_y1, 0)],
    )
    out = out[
        :,
        max(-pad_y0, 0) : out.shape[1] - max(-pad_y1, 0),
        max(-pad_x0, 0) : out.shape[2] - max(-pad_x1, 0),
        :,
    ]
    out = out.permute(0, 3, 1, 2).reshape(
        -1, 1, in_h * up + pad_y0 + pad_y1,
        in_w * up + pad_x0 + pad_x1,
    )
    weight = torch.flip(kernel, [0, 1]).view(1, 1, kernel_h, kernel_w)
    out = F.conv2d(out, weight)
    out = out.reshape(
        -1, minor,
        in_h * up + pad_y0 + pad_y1 - kernel_h + 1,
        in_w * up + pad_x0 + pad_x1 - kernel_w + 1,
    )
    out = out.permute(0, 2, 3, 1)[:, ::down, ::down, :]
    out_h = (in_h * up + pad_y0 + pad_y1 - kernel_h) // down + 1
    out_w = (in_w * up + pad_x0 + pad_x1 - kernel_w) // down + 1
    return out.reshape(-1, channel, out_h, out_w)
