"""Frozen PWC and explicit native/reference coordinate conventions."""
from pathlib import Path

import torch
from torch import nn


def flow_to_positions(flow: torch.Tensor) -> torch.Tensor:
    """Native (dx,dy) flow B,T,2,H,W -> reference (row,col) B,T,H,W,2."""
    if flow.ndim != 5 or flow.shape[2] != 2:
        raise ValueError('Expected flow (B,T,2,H,W)')
    h, w = flow.shape[-2:]
    y, x = torch.meshgrid(torch.arange(h, device=flow.device, dtype=flow.dtype),
                          torch.arange(w, device=flow.device, dtype=flow.dtype), indexing='ij')
    return torch.stack((y, x), -1) + flow[:, :, [1, 0]].permute(0, 1, 3, 4, 2)


class FrozenPWC(nn.Module):
    """Shared pretrained estimator; accepts RGB bursts B,T,C,H,W."""

    def __init__(self, weights_path: str | Path, pair_batch_size: int = 1):
        super().__init__()
        if pair_batch_size < 1:
            raise ValueError('pair_batch_size must be positive')
        from ..pwcnet import PWCNet
        self.net = PWCNet(weights_path=weights_path, rgb2bgr=False)
        self.net.requires_grad_(False)
        self.pair_batch_size = pair_batch_size
        self.train(False)

    def train(self, mode: bool = True):
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, burst: torch.Tensor, *, bidirectional: bool = True):
        b, t, c, h, w = burst.shape
        if t < 2 or c != 3:
            raise ValueError('PWC requires an RGB burst with at least two frames')
        ref = burst[:, :1].expand(-1, t - 1, -1, -1, -1).reshape(-1, c, h, w)
        other = burst[:, 1:].reshape(-1, c, h, w)
        to_ref, from_ref = [], []
        for start in range(0, len(ref), self.pair_batch_size):
            r, o = ref[start:start+self.pair_batch_size], other[start:start+self.pair_batch_size]
            # Wrapper arguments are (source, target): result lives on target.
            to_ref.append(self.net(r, o))
            if bidirectional:
                from_ref.append(self.net(o, r))
        zero = burst.new_zeros(b, 1, 2, h, w)
        frame_to_ref = torch.cat((zero, torch.cat(to_ref).reshape(b, t-1, 2, h, w)), 1)
        ref_to_frame = (torch.cat((zero, torch.cat(from_ref).reshape(b, t-1, 2, h, w)), 1)
                        if bidirectional else None)
        if not torch.isfinite(frame_to_ref).all() or (ref_to_frame is not None and not torch.isfinite(ref_to_frame).all()):
            raise FloatingPointError('PWC returned non-finite flow')
        return ref_to_frame, frame_to_ref
