"""Convolutional building blocks of DCGFormer.

All blocks are anisotropic: convolutions use (1, 3, 3) kernels and the
down/up-sampling acts only on the B-scan plane (H, W), so the sparse depth
axis D (the B-scans of a volume) is never resampled by the CNN.
"""
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _safe_gn_groups(num_channels: int, max_groups: int = 8) -> int:
    """Largest number of GroupNorm groups <= ``max_groups`` that divides ``num_channels``."""
    g = min(max_groups, num_channels)
    while g > 1 and (num_channels % g != 0):
        g -= 1
    return g


class StochasticDepth(nn.Module):
    """DropPath on residual branches (identity in eval mode or when ``drop_prob == 0``)."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob <= 0.0:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.empty(shape, dtype=x.dtype, device=x.device).bernoulli_(keep) / keep
        return x * mask


class ConvBlock(nn.Module):
    """Conv3d (1x3x3) -> GroupNorm -> GELU.

    With ``separable=True`` the spatial convolution is depthwise (one (1,3,3)
    filter per channel) followed by a 1x1x1 pointwise convolution.
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: Tuple[int, int, int] = (1, 3, 3),
        max_gn_groups: int = 8,
        separable: bool = False,
    ):
        super().__init__()
        pad = (kernel_size[0] // 2, kernel_size[1] // 2, kernel_size[2] // 2)
        spatial_k = kernel_size[0] * kernel_size[1] * kernel_size[2]
        if separable and in_ch > 1 and spatial_k > 1:
            self.conv = nn.Sequential(
                nn.Conv3d(in_ch, in_ch, kernel_size=kernel_size, padding=pad, groups=in_ch, bias=False),
                nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False),
            )
        else:
            self.conv = nn.Conv3d(in_ch, out_ch, kernel_size=kernel_size, padding=pad, bias=False)
        self.norm = nn.GroupNorm(_safe_gn_groups(out_ch, max_gn_groups), out_ch)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class EncoderStage(nn.Module):
    """Anisotropic encoder block (AEB): two ConvBlocks, a skip output and a (1,2,2) strided downsampling."""

    def __init__(self, in_ch: int, out_ch: int, separable: bool = False):
        super().__init__()
        self.conv1 = ConvBlock(in_ch, out_ch, separable=separable)
        self.conv2 = ConvBlock(out_ch, out_ch, separable=separable)
        self.se = nn.Identity()  # kept for checkpoint-name compatibility (no parameters)
        self.downsample = nn.Conv3d(out_ch, out_ch, kernel_size=(1, 2, 2), stride=(1, 2, 2))

    def forward(self, x: torch.Tensor):
        x = self.conv1(x)
        skip = self.se(self.conv2(x))
        return self.downsample(skip), skip


class DecoderStageCond(nn.Module):
    """Surface-guided decoder stage (SGD).

    The upsampled features, the encoder skip and the tanh-scaled signed
    distances to the surfaces predicted at the previous (coarser) scale are
    concatenated before two ConvBlocks.
    """

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, num_surfaces: int, separable: bool = False):
        super().__init__()
        self.upsample = nn.ConvTranspose3d(in_ch, out_ch, kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.conv1 = ConvBlock(out_ch + skip_ch + num_surfaces, out_ch, separable=separable)
        self.conv2 = ConvBlock(out_ch, out_ch, separable=separable)

    def forward(self, x: torch.Tensor, skip: torch.Tensor, dist: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
        return self.conv2(self.conv1(torch.cat([x, skip, dist.to(x.dtype)], dim=1)))


class ConfidenceGate(nn.Module):
    """Confidence gate g = sigmoid(a * (c - b)) of the surface peak probability c (a, b learned)."""

    def __init__(self, a_init: float = 10.0, b_init: float = 0.3):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(float(a_init)))
        self.b = nn.Parameter(torch.tensor(float(b_init)))

    def forward(self, conf: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.a * (conf.float() - self.b))
