"""PWC-Net wrapper vendored from jakubsadel/deep-burst-sr.

Preserves the architecture + weight format used by the colleague's
`models/alignment/pwcnet.py`, but replaces the CuPy/CUDA correlation layer
with a pure-PyTorch cost-volume implementation so the network runs on
Windows / CPU without CuPy.

The only entry point you need is ``PWCNetFlowEstimator`` at the bottom.

Example:
    est = PWCNetFlowEstimator(weights_path, device="cuda")
    flow = est.estimate(target=hr, source=lr_ref_up)
    # flow: (B, 2, H, W) in target (HR) coords.
    # Semantics: at target pixel (y, x), matching source pixel is
    # (y + flow[:, 1, y, x], x + flow[:, 0, y, x]).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------------------------------------------------------
# Pure-PyTorch correlation (drop-in replacement for the CuPy kernel)
# -----------------------------------------------------------------------------

def _function_correlation(ten_first: torch.Tensor, ten_second: torch.Tensor) -> torch.Tensor:
    """Dense cost volume over a 9x9 window (max_displacement=4).

    Matches the semantics of the vendored PWCNet correlation layer
    in deep-burst-sr:

        out[b, dy * 9 + dx + 40, y, x] =
            mean_c  ten_first[b, c, y, x] * ten_second[b, c, y + dy, x + dx]

    Args:
        ten_first, ten_second: (B, C, H, W) feature maps (same shape).

    Returns:
        (B, 81, H, W) cost volume, indexed in ten_first coordinates.
    """
    D = 4
    B, C, H, W = ten_first.shape
    ten_second_padded = F.pad(ten_second, [D, D, D, D])
    costs = []
    for dy in range(-D, D + 1):
        for dx in range(-D, D + 1):
            shifted = ten_second_padded[
                :, :, D + dy : D + dy + H, D + dx : D + dx + W
            ]
            costs.append((ten_first * shifted).mean(dim=1, keepdim=True))
    return torch.cat(costs, dim=1)


# -----------------------------------------------------------------------------
# Backward-warp helper (verbatim from deep-burst-sr, minus the caches so it
# stays stateless and scripting-safe for our purposes)
# -----------------------------------------------------------------------------

def _backwarp(ten_input: torch.Tensor, ten_flow: torch.Tensor) -> torch.Tensor:
    B, C, H, W = ten_input.shape
    device, dtype = ten_input.device, ten_input.dtype

    xs = torch.linspace(-1.0 + 1.0 / W, 1.0 - 1.0 / W, W, device=device, dtype=dtype)
    ys = torch.linspace(-1.0 + 1.0 / H, 1.0 - 1.0 / H, H, device=device, dtype=dtype)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    base_grid = torch.stack([grid_x, grid_y], dim=0).unsqueeze(0).expand(B, -1, -1, -1)

    flow_norm = torch.cat(
        [
            ten_flow[:, 0:1] / ((W - 1.0) / 2.0),
            ten_flow[:, 1:2] / ((H - 1.0) / 2.0),
        ],
        dim=1,
    )

    partial = ten_flow.new_ones((B, 1, H, W))
    ten_input_aug = torch.cat([ten_input, partial], dim=1)
    sample_grid = (base_grid + flow_norm).permute(0, 2, 3, 1)
    out = F.grid_sample(ten_input_aug, sample_grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    mask = out[:, -1:].clone()
    mask = (mask > 0.999).to(dtype)
    return out[:, :-1].contiguous() * mask


# -----------------------------------------------------------------------------
# PWC-Net architecture (structurally identical to deep-burst-sr's Network)
# -----------------------------------------------------------------------------

class _Extractor(nn.Module):
    def __init__(self):
        super().__init__()

        def block(in_ch, out_ch):
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, stride=2, padding=1),
                nn.LeakyReLU(negative_slope=0.1, inplace=False),
                nn.Conv2d(out_ch, out_ch, 3, padding=1),
                nn.LeakyReLU(negative_slope=0.1, inplace=False),
                nn.Conv2d(out_ch, out_ch, 3, padding=1),
                nn.LeakyReLU(negative_slope=0.1, inplace=False),
            )

        self.netOne = block(3, 16)
        self.netTwo = block(16, 32)
        self.netThr = block(32, 64)
        self.netFou = block(64, 96)
        self.netFiv = block(96, 128)
        self.netSix = block(128, 196)

    def forward(self, x):
        one = self.netOne(x)
        two = self.netTwo(one)
        thr = self.netThr(two)
        fou = self.netFou(thr)
        fiv = self.netFiv(fou)
        six = self.netSix(fiv)
        return [one, two, thr, fou, fiv, six]


class _Decoder(nn.Module):
    def __init__(self, int_level: int):
        super().__init__()
        previous = [None, None, 81 + 32 + 2 + 2, 81 + 64 + 2 + 2, 81 + 96 + 2 + 2,
                    81 + 128 + 2 + 2, 81, None][int_level + 1]
        current = [None, None, 81 + 32 + 2 + 2, 81 + 64 + 2 + 2, 81 + 96 + 2 + 2,
                   81 + 128 + 2 + 2, 81, None][int_level]

        if int_level < 6:
            self.netUpflow = nn.ConvTranspose2d(2, 2, 4, stride=2, padding=1)
            self.netUpfeat = nn.ConvTranspose2d(
                previous + 128 + 128 + 96 + 64 + 32, 2, 4, stride=2, padding=1
            )
            self.fltBackwarp = [None, None, None, 5.0, 2.5, 1.25, 0.625, None][int_level + 1]
        self.int_level = int_level

        self.netOne = nn.Sequential(nn.Conv2d(current, 128, 3, padding=1),
                                    nn.LeakyReLU(0.1, inplace=False))
        self.netTwo = nn.Sequential(nn.Conv2d(current + 128, 128, 3, padding=1),
                                    nn.LeakyReLU(0.1, inplace=False))
        self.netThr = nn.Sequential(nn.Conv2d(current + 128 + 128, 96, 3, padding=1),
                                    nn.LeakyReLU(0.1, inplace=False))
        self.netFou = nn.Sequential(nn.Conv2d(current + 128 + 128 + 96, 64, 3, padding=1),
                                    nn.LeakyReLU(0.1, inplace=False))
        self.netFiv = nn.Sequential(nn.Conv2d(current + 128 + 128 + 96 + 64, 32, 3, padding=1),
                                    nn.LeakyReLU(0.1, inplace=False))
        self.netSix = nn.Sequential(nn.Conv2d(current + 128 + 128 + 96 + 64 + 32, 2, 3, padding=1))

    def forward(self, ten_first, ten_second, obj_previous):
        if obj_previous is None:
            ten_volume = F.leaky_relu(_function_correlation(ten_first, ten_second), 0.1)
            ten_feat = ten_volume
        else:
            ten_flow = self.netUpflow(obj_previous["tenFlow"])
            ten_feat = self.netUpfeat(obj_previous["tenFeat"])
            warped = _backwarp(ten_second, ten_flow * self.fltBackwarp)
            ten_volume = F.leaky_relu(_function_correlation(ten_first, warped), 0.1)
            ten_feat = torch.cat([ten_volume, ten_first, ten_flow, ten_feat], dim=1)

        ten_feat = torch.cat([self.netOne(ten_feat), ten_feat], dim=1)
        ten_feat = torch.cat([self.netTwo(ten_feat), ten_feat], dim=1)
        ten_feat = torch.cat([self.netThr(ten_feat), ten_feat], dim=1)
        ten_feat = torch.cat([self.netFou(ten_feat), ten_feat], dim=1)
        ten_feat = torch.cat([self.netFiv(ten_feat), ten_feat], dim=1)
        ten_flow = self.netSix(ten_feat)

        return {"tenFlow": ten_flow, "tenFeat": ten_feat}


class _Refiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.netMain = nn.Sequential(
            nn.Conv2d(81 + 32 + 2 + 2 + 128 + 128 + 96 + 64 + 32, 128, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=False),
            nn.Conv2d(128, 128, 3, padding=2, dilation=2),
            nn.LeakyReLU(0.1, inplace=False),
            nn.Conv2d(128, 128, 3, padding=4, dilation=4),
            nn.LeakyReLU(0.1, inplace=False),
            nn.Conv2d(128, 96, 3, padding=8, dilation=8),
            nn.LeakyReLU(0.1, inplace=False),
            nn.Conv2d(96, 64, 3, padding=16, dilation=16),
            nn.LeakyReLU(0.1, inplace=False),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=False),
            nn.Conv2d(32, 2, 3, padding=1),
        )

    def forward(self, x):
        return self.netMain(x)


class _Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.netExtractor = _Extractor()
        self.netTwo = _Decoder(2)
        self.netThr = _Decoder(3)
        self.netFou = _Decoder(4)
        self.netFiv = _Decoder(5)
        self.netSix = _Decoder(6)
        self.netRefiner = _Refiner()

    def forward(self, ten_first, ten_second):
        feats_first = self.netExtractor(ten_first)
        feats_second = self.netExtractor(ten_second)
        obj = self.netSix(feats_first[-1], feats_second[-1], None)
        obj = self.netFiv(feats_first[-2], feats_second[-2], obj)
        obj = self.netFou(feats_first[-3], feats_second[-3], obj)
        obj = self.netThr(feats_first[-4], feats_second[-4], obj)
        obj = self.netTwo(feats_first[-5], feats_second[-5], obj)
        return obj["tenFlow"] + self.netRefiner(obj["tenFeat"])


# -----------------------------------------------------------------------------
# Public wrapper
# -----------------------------------------------------------------------------

class PWCNetFlowEstimator(nn.Module):
    """Pretrained PWC-Net wrapper with size handling and a clean API.

    Args:
        weights_path: Path to ``pwcnet-network-default.pth``.
        device: Torch device string.
        rgb2bgr: Set True if the weights expect BGR input (matches the
            colleague's `rgb2bgr` flag in deep-burst-sr).

    Notes on sizing:
        PWC-Net requires H and W divisible by 64. Inputs are **bilinearly
        resized** to the next multiple of 64 in each dim (matching
        deep-burst-sr's behaviour), PWC runs, and the flow is resized back
        to the original size with per-axis rescaling so flow values stay in
        pixel units of the input.
    """

    def __init__(
        self,
        weights_path: Union[str, Path] | None = None,
        device: str = "cuda",
        rgb2bgr: bool = False,
        freeze: bool = True,
    ):
        super().__init__()
        self.net = _Network()
        self.rgb2bgr = rgb2bgr
        self.freeze = freeze

        if weights_path is not None:
            state = torch.load(str(weights_path), map_location="cpu")
            remapped = {k.replace("module", "net"): v for k, v in state.items()}
            self.net.load_state_dict(remapped)

        if freeze:
            self.net.eval()
            for p in self.net.parameters():
                p.requires_grad_(False)

        self.to(device)
        self._device = torch.device(device)

    def forward(self, target: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        """Co-trainable forward — gradients flow through PWC if its
        parameters have ``requires_grad=True``. Use ``estimate(...)`` for
        guaranteed inference-only with ``torch.no_grad()``."""
        return self._estimate(target, source)

    @torch.no_grad()
    def estimate(self, target: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        """Inference-only wrapper for ``forward`` — always under ``no_grad``."""
        return self._estimate(target, source)

    def _estimate(self, target: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        """Flow from ``target`` to ``source`` coords.

        Args:
            target: (B, 3, H, W), the reference image in [0, 1].
            source: (B, 3, H, W), the image whose pixels we want to
                localise in the target frame, also in [0, 1].

        Returns:
            flow: (B, 2, H, W). Channel 0 = fx, channel 1 = fy.
            Backward-warp convention: at target pixel (y, x), the matching
            source pixel is at (y + fy, x + fx).
        """
        if target.shape != source.shape:
            raise ValueError(
                f"target/source shape mismatch: {tuple(target.shape)} vs {tuple(source.shape)}"
            )
        if target.ndim != 4 or target.shape[1] != 3:
            raise ValueError(f"Expected (B, 3, H, W), got {tuple(target.shape)}")

        # Use the actual device of the network's parameters — `self._device`
        # is only the construction-time hint and may be stale after the
        # model is later moved (e.g. via ``model.to('cuda')``).
        net_device = next(self.net.parameters()).device
        target = target.to(net_device, non_blocking=True)
        source = source.to(net_device, non_blocking=True)
        if self.rgb2bgr:
            target = target[:, [2, 1, 0]].contiguous()
            source = source[:, [2, 1, 0]].contiguous()

        H_in, W_in = target.shape[-2], target.shape[-1]
        H_proc = int(math.ceil(H_in / 64.0) * 64)
        W_proc = int(math.ceil(W_in / 64.0) * 64)

        target_re = F.interpolate(target, size=(H_proc, W_proc), mode="bilinear", align_corners=False)
        source_re = F.interpolate(source, size=(H_proc, W_proc), mode="bilinear", align_corners=False)

        flow_lr = self.net(target_re, source_re)
        # Upsample flow to input size; PWC output is at stride 4 internally
        flow = 20.0 * F.interpolate(flow_lr, size=(H_in, W_in), mode="bilinear", align_corners=False)
        sx = float(W_in) / float(W_proc)
        sy = float(H_in) / float(H_proc)
        flow = torch.stack([flow[:, 0] * sx, flow[:, 1] * sy], dim=1)
        return flow.contiguous()


__all__ = ["PWCNetFlowEstimator"]
