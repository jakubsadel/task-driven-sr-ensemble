"""MagNAt v4: Gaussian bipartite upsampling + character codebook attention.

Changes from v3:

1. **GaussianBipartiteUp** replaces SplineConv in the LR→HR bipartite path.
   SpectralLift-style kernel (from graph-sr/MAGellan_v2): edge weights are
   a softmax over Gaussian kernels of relative position, with a learnable σ
   (per-frame or scalar). Cheaper than SplineConv (no B-spline basis eval)
   and sharper — small σ naturally concentrates contribution on the
   nearest LR neighbor, preserving high-frequency content better than
   SplineConv's smoothing basis.

2. **Character codebook cross-attention** added after the HR aggregation.
   A learnable codebook of ``num_codebook`` prototype vectors (e.g. 36 for
   alphanumeric). Each HR query softly attends to these prototypes via
   content-based scaled dot-product attention. Inductive prior: "SR output
   at a text region should look like one of the known character prototypes".
   The codebook output is added as a residual to the LR-derived HR
   features, leaving the rest of MagNAt v3's architecture untouched.

3. **Dual SR output** via HR-alignment warping. ``_forward`` returns two
   images through ``batch``:
     * ``batch.sr_draft`` — raw output at default (LR_ref-aligned) HR
       positions. This is what ships at inference and what OCR sees.
     * returned ``sr``     — ``sr_draft`` warped into the HR camera frame
       via ``grid_sample`` using the precomputed LR_ref↔HR flow
       (``batch.hr_flow``). This is the target for pixel-fidelity losses
       (L1/Sobel/PSNR/SSIM). When ``hr_flow`` is absent (inference), the
       warp is skipped and ``sr == sr_draft``.

Everything else (LR encoder, online PWC flow, HR-side scatter +
conv-block + leading-residual) is inherited unchanged.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric as tg
from torch_geometric.utils import softmax as tg_softmax

from srforge.data import GraphEntry
from srforge.registry import register_class

from task_driven_sr.inference.models.architectures.magnat.models.magnat_v3 import MagNAt_v3
from srforge.nn.graph.transforms import cartesian


class GaussianBipartiteUp(nn.Module):
    """Bipartite LR→HR message passing with a learnable Gaussian kernel.

    For each HR target ``i`` and LR source ``j`` connected by an edge::

        rel = pos_j - pos_i                    # 2D vector in LR-coord units
        score = -||rel||² / (2 σ²)             # scalar per edge
        w = softmax_over_j_for_i(score)        # per-HR normalised weights
        out_i = Σ_j w_ij · Linear(x_j)

    ``σ`` can be scalar (``num_frames=1``) or per-frame
    (``num_frames>1``). Per-frame σ lets the model learn per-burst-frame
    reliability: well-aligned frames get small σ → sharper, more
    concentrated contribution; noisy frames get large σ → diffused,
    effectively downweighted contribution.

    Args:
        in_dim: LR node feature dim.
        out_dim: HR node feature dim.
        num_frames: If ``1``, a single scalar σ shared across all sources.
            If ``K``, a learnable σ_f per frame index, picked per edge via
            the ``src_frame`` argument to :meth:`forward`.
        sigma_init: Initial σ (same units as ``rel``).
        sigma_bounds: ``(lo, hi)`` clamp, matches MAGellan_v2's SpectralLift.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_frames: int = 1,
        sigma_init: float = 1.0,
        # Floor raised from 0.3 -> 0.5 after observing σ pinned at the
        # old 0.3 floor while training with variable LR shapes (PWC was
        # only co-trained at scale=2). σ=0.3 leaves zero slack for sub-px
        # PWC errors at extreme quanta → character strokes wobble
        # epoch-to-epoch.
        sigma_bounds: tuple[float, float] = (0.5, 6.0),
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.num_frames = int(num_frames)
        self.sigma_lo, self.sigma_hi = sigma_bounds

        self.lin = nn.Linear(self.in_dim, self.out_dim)
        # inverse softplus of sigma_init — keeps softplus(raw_sigma) = sigma_init
        inv_softplus = math.log(math.expm1(float(sigma_init)))
        raw = torch.full((self.num_frames,), inv_softplus)
        self.raw_sigma = nn.Parameter(raw)

    def forward(
        self,
        x_src: torch.Tensor,
        edge_index: torch.Tensor,
        rel_pos: torch.Tensor,
        dst_count: int,
        src_frame: Optional[torch.Tensor] = None,
        pos_scale: Optional[Tuple[float, float]] = None,
    ) -> torch.Tensor:
        """
        Args:
            x_src: ``(N_lr, in_dim)`` LR node features.
            edge_index: ``(2, E)`` with row 0 = src (LR), row 1 = dst (HR).
            rel_pos: ``(E, 2)`` relative position per edge (``pos_src - pos_dst``).
            dst_count: total number of HR query nodes (for scatter dim_size).
            src_frame: ``(N_lr,)`` long tensor of frame index per LR node.
                If ``None`` or ``num_frames==1``, uses the single scalar σ.
            pos_scale: Optional ``(scale_y, scale_x)`` per-axis multiplier
                applied to ``rel_pos`` before computing dist². When set to
                ``(H_hr / H_lr, W_hr / W_lr)``, σ is reinterpreted in
                **HR-pixel units** rather than LR-pixel units — making the
                Gaussian footprint scale-invariant across the
                ``lr_scale_quanta`` range. ``None`` (default) preserves
                legacy LR-unit semantics.
        """
        src = edge_index[0]
        dst = edge_index[1]

        if pos_scale is not None:
            sy, sx = float(pos_scale[0]), float(pos_scale[1])
            scaled = rel_pos * rel_pos.new_tensor([sy, sx])
            dist2 = (scaled * scaled).sum(dim=-1)
        else:
            dist2 = (rel_pos * rel_pos).sum(dim=-1)  # (E,)

        if self.num_frames == 1 or src_frame is None:
            sigma = F.softplus(self.raw_sigma[0]).clamp(self.sigma_lo, self.sigma_hi)
            scores = -dist2 / (2.0 * sigma * sigma + 1e-8)
        else:
            sigma_per_frame = F.softplus(self.raw_sigma).clamp(self.sigma_lo, self.sigma_hi)
            sigma_per_edge = sigma_per_frame[src_frame[src]]
            scores = -dist2 / (2.0 * sigma_per_edge * sigma_per_edge + 1e-8)

        # Group-normalise within each HR target.
        weights = tg_softmax(scores, dst, num_nodes=dst_count)  # (E,)

        x_proj = self.lin(x_src)  # (N_lr, out_dim)
        msg = weights.unsqueeze(-1) * x_proj[src]  # (E, out_dim)

        out = msg.new_zeros(dst_count, self.out_dim)
        out.index_add_(0, dst, msg)
        return out


class CharacterCodebookAttention(nn.Module):
    """Cross-attention from HR queries to a learnable character codebook.

    Injects a text-prior into the SR output. HR queries attend (content-
    based scaled dot-product) over ``num_codebook`` learnable prototype
    vectors — e.g. 36 for ``[A-Z0-9]`` in license plates. Output is a
    residual added to the LR-derived HR features.

    This is pure graph-representation territory: impossible in a pixel-
    shuffle SR head, natural here because HR queries are already a set of
    feature vectors we can cross-attend over any other set.
    """

    def __init__(
        self,
        feat_dim: int,
        num_codebook: int = 36,
        init_std: float = 0.02,
        init_temperature: float = 1.0,
        learnable_temperature: bool = False,
        use_cosine_attention: bool = False,
    ) -> None:
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.num_codebook = int(num_codebook)
        self.scale = 1.0 / math.sqrt(feat_dim)
        self.use_cosine_attention = bool(use_cosine_attention)

        self.codebook_key = nn.Parameter(torch.randn(num_codebook, feat_dim) * init_std)
        self.codebook_val = nn.Parameter(torch.randn(num_codebook, feat_dim) * init_std)
        self.q_proj = nn.Linear(feat_dim, feat_dim, bias=False)
        self.out_proj = nn.Linear(feat_dim, feat_dim, bias=False)

        # Inverse temperature for the softmax. Without this scaling, with
        # ``init_std=0.02`` and 1/√d the pre-softmax scores are O(0.003) →
        # softmax ≈ uniform 1/N → gradient of softmax at uniform is
        # vanishingly small → codebook attention can't escape its
        # uniform-init saddle point. The diagnostic in
        # ``tools/probe_residual.py`` showed entropy stuck at log(N) and
        # the codebook supervision loss stalled at ``-log(1/N)``.
        #
        # ``init_temperature=0.1`` (=> inverse-temp 10) makes attention
        # 10× sharper. We keep this **non-learnable by default** because
        # in the MagKP_v1 v1 patch attempt the learnable variant received
        # ~zero gradient (its parameter never moved from init) — the
        # gradient through the codebook was bottlenecked elsewhere. Even
        # once that's fixed, leaving inv-temperature as a constant buffer
        # avoids a slow drift back to ``inv_t=1`` (uniform regime) under
        # weak gradient pressure. Set ``learnable_temperature=True`` to
        # restore the legacy learnable variant.
        inv_t = 1.0 / float(init_temperature)
        log_inv_t = torch.tensor(math.log(inv_t), dtype=torch.float32)
        if learnable_temperature:
            self.log_inv_temperature = nn.Parameter(log_inv_t)
        else:
            self.register_buffer("log_inv_temperature", log_inv_t, persistent=True)

    def forward(
        self, hr_feat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            hr_feat: ``(N_hr, feat_dim)``.
        Returns:
            ``(residual, attention)`` where residual is
            ``(N_hr, feat_dim)`` character-aware contribution (added to
            HR features by the caller) and attention is the raw
            pre-detach softmax ``(N_hr, num_codebook)`` — the caller is
            expected to stash it on the graph entry so downstream losses
            (e.g. :class:`CodebookCharSupervision`) see the gradient path
            and observers read the distribution.
        """
        q = self.q_proj(hr_feat)                                  # (N_hr, F)
        inv_t = self.log_inv_temperature.exp()
        if self.use_cosine_attention:
            # Cosine attention — normalises q and K to unit length so the
            # pre-softmax score spread depends only on directional
            # similarity and the inverse-temperature, NOT on the magnitude
            # of the input features. The scaled-dot-product variant has a
            # silent failure mode when feature magnitudes are small (e.g.
            # KPConvBipartite outputs |·|.mean ≈ 0.016 in MagKP_v1): the
            # 1/√d-scaled inner product produces score spread O(0.005),
            # softmax stays effectively uniform, and the codebook can't
            # escape its uniform-attention saddle no matter how much
            # ``inv_t`` you crank. Cosine attention sidesteps this — with
            # |q|=|k|=1 and inv_t=10, scores live in [-10, 10] and
            # softmax produces meaningfully spiky weights. ``self.scale``
            # is unused in this branch.
            q_norm = F.normalize(q, p=2, dim=-1)
            k_norm = F.normalize(self.codebook_key, p=2, dim=-1)
            scores = (q_norm @ k_norm.t()) * inv_t                # (N_hr, C)
        else:
            scores = (q @ self.codebook_key.t()) * self.scale * inv_t   # (N_hr, C)
        weights = F.softmax(scores, dim=-1)                        # (N_hr, C)
        cb = weights @ self.codebook_val                           # (N_hr, F)
        return self.out_proj(cb), weights


@register_class
class MagNAt_v4(MagNAt_v3):
    """MagNAt v3 with Gaussian bipartite upsampling + character codebook.

    Overrides only :meth:`_upscale_variable_hr`. Everything else —
    LR encoder, online PWC, ``_upscale_and_finalize`` container, leading
    residual — is inherited from v3/v2.

    Args extend :class:`MagNAt_v3`:
        codebook_size: Number of character prototypes. 36 for
            ``[0-9A-Z]``. Set to 0 to disable the codebook branch.
        num_frames_sigma: If > 1, ``GaussianBipartiteUp`` uses a separate
            learnable σ per frame. Requires ``batch.frame_ids`` to be
            present on each LR node. Default 1 (scalar σ, frame-agnostic).
        gauss_sigma_init: Initial σ for the Gaussian kernel.
    """

    def __init__(
        self,
        *args,
        codebook_size: int = 36,
        num_frames_sigma: int = 1,
        gauss_sigma_init: float = 1.0,
        **kwargs,
    ) -> None:
        # MagNAt_v2 doesn't store ``d`` on self; capture it from kwargs
        # before super() consumes them.
        d = int(kwargs.get("d", 56))
        super().__init__(*args, **kwargs)
        self._feat_dim = d

        self.gauss_up = GaussianBipartiteUp(
            in_dim=d,
            out_dim=d,
            num_frames=int(num_frames_sigma),
            sigma_init=float(gauss_sigma_init),
        )
        self.num_frames_sigma = int(num_frames_sigma)

        self.codebook_size = int(codebook_size)
        if self.codebook_size > 0:
            self.codebook = CharacterCodebookAttention(
                feat_dim=d, num_codebook=self.codebook_size
            )
        else:
            self.codebook = None

    # -------- overrides --------------------------------------------------

    def _compute_pos_scale(self, batch: GraphEntry) -> Tuple[float, float]:
        """Per-batch ``(scale_y, scale_x) = (H_hr / H_lr, W_hr / W_lr)``.

        Used by the bipartite Gaussian to interpret ``rel_pos`` (which
        lives in LR-pixel units) in HR-pixel units instead — making σ's
        footprint scale-invariant across the ``lr_scale_quanta`` range.

        ``hr_image_shape`` is set by ``AttachDefaultHrPos`` /
        ``AttachHrPosFromFlow``; ``nodes_org_shape`` carries the LR shape
        that ``MultiImageToGraphEntry`` recorded at graph-build time. Both
        come from the dataset transforms and are constant per batch under
        ``HomogeneousBatchSampler``. Falls back to ``(self.scale,
        self.scale)`` if either tensor is missing — preserves legacy
        behaviour for older entries.
        """
        nodes_shape = getattr(batch, "nodes_org_shape", None)
        his = getattr(batch, "hr_image_shape", None)
        if nodes_shape is None or his is None:
            return (float(self.scale), float(self.scale))
        # nodes_org_shape is a list (one per sample). HomogeneousBatch
        # guarantees same shape across samples → take [0].
        ns0 = nodes_shape[0]
        H_lr = int(ns0[-2])
        W_lr = int(ns0[-1])
        if his.ndim == 2:
            H_hr = int(his[0, 0].item())
            W_hr = int(his[0, 1].item())
        else:
            H_hr = int(his[0].item())
            W_hr = int(his[1].item())
        if H_lr <= 0 or W_lr <= 0:
            return (float(self.scale), float(self.scale))
        return (H_hr / float(H_lr), W_hr / float(W_lr))

    def _upscale_variable_hr(self, batch: GraphEntry, x: torch.Tensor) -> torch.Tensor:
        """Gaussian-bipartite version of v2's kNN-SplineConv upscaling.

        Mirrors ``MagNAt_v2._upscale_variable_hr``'s kNN graph construction
        but replaces the SplineConv aggregation with
        :class:`GaussianBipartiteUp` and optionally adds a character-
        codebook residual.
        """
        hr_pos = batch.hr_pos
        hr_count = batch.hr_count.long().view(-1)
        k = self.hr_pos_k
        device = x.device

        hr_batch_idx = torch.arange(
            hr_count.shape[0], device=device
        ).repeat_interleave(hr_count)

        # For each HR node, its k nearest LR nodes. Same convention as v2:
        # final assign_index has row 0 = LR (src), row 1 = HR (dst).
        knn_index = tg.nn.knn(
            batch.pos, hr_pos, k=k,
            batch_x=batch.batch, batch_y=hr_batch_idx,
        )
        assign_index = torch.stack([knn_index[1], knn_index[0]], dim=0)

        # Raw relative positions per edge (no cartesian normalisation — the
        # Gaussian kernel is distance-based, so we need actual LR-coord
        # units, same as MAGellan_v2's SpectralLift expects).
        src = assign_index[0]
        dst = assign_index[1]
        rel_pos = batch.pos[src] - hr_pos[dst]

        # Per-frame σ path: look up which burst frame each LR source belongs
        # to. frame_ids is (B, K) in the PyG batch; pos is (total_N_lr, 2);
        # we need (total_N_lr,) mapping LR-node-index -> frame index.
        src_frame = None
        if self.num_frames_sigma > 1 and hasattr(batch, "frame_ids"):
            # Conservative: only use per-frame σ when we can identify frames
            # per node. Skip if the batch doesn't carry that info.
            src_frame = getattr(batch, "lr_node_frame", None)

        # Scale-invariant Gaussian: convert per-edge LR-unit displacement
        # into HR-unit displacement before the σ kernel. With
        # ``lr_scale_quanta`` producing LR shapes that span a ~3× range,
        # this makes σ's footprint constant in HR-pixel space across the
        # whole training distribution. ``HomogeneousBatchSampler``
        # guarantees uniform LR/HR shape within each batch, so a single
        # ``(scale_y, scale_x)`` scalar pair per batch is correct.
        pos_scale = self._compute_pos_scale(batch)

        hr_features = self.gauss_up(
            x_src=x,
            edge_index=assign_index,
            rel_pos=rel_pos,
            dst_count=hr_pos.size(0),
            src_frame=src_frame,
            pos_scale=pos_scale,
        )

        if self.codebook is not None:
            cb_residual, cb_attention = self.codebook(hr_features)
            hr_features = hr_features + cb_residual
            # Stash attention on the batch so losses / observers can read
            # it through the normal IO path (keeps the gradient alive).
            batch.codebook_attention = cb_attention

        return hr_features

    def _warp_to_hr_space(
        self, sr_draft: torch.Tensor, batch: GraphEntry
    ) -> torch.Tensor:
        """Warp ``sr_draft`` (LR_ref-aligned) into the HR camera frame.

        ``batch.hr_flow`` is (B, 2, H_hr, W_hr) with channel 0 = fx,
        channel 1 = fy, produced by PWC on ``pwc(HR, LR_up)``. Its
        semantics (matching ``AttachHrPosFromFlow``): at HR pixel
        ``(y, x)``, the matching LR_up content sits at
        ``(y + fy, x + fx)``. Since ``sr_draft`` is rendered at default
        hr_pos (LR_ref frame at HR resolution), the same flow maps it to
        HR space::

            aligned_sr[y, x] = sr_draft[y + fy, x + fx]

        Uses ``align_corners=False`` (center-pixel convention,
        consistent with the bicubic upsample that precedes PWC).
        """
        flow = batch.hr_flow
        B, _, H, W = sr_draft.shape

        # MultiImageToGraphEntry adds a leading dim to spatial tensors, then
        # PyG batching concatenates along it. Either (B, 2, H, W) or a
        # reshapeable layout is fine.
        if flow.dim() == 4 and flow.shape[0] != B:
            flow = flow.view(B, 2, H, W)
        elif flow.dim() == 3:
            flow = flow.unsqueeze(0).expand(B, -1, -1, -1)

        flow = flow.to(device=sr_draft.device, dtype=sr_draft.dtype)

        ys = torch.linspace(0.5, H - 0.5, H, device=sr_draft.device, dtype=sr_draft.dtype)
        xs = torch.linspace(0.5, W - 0.5, W, device=sr_draft.device, dtype=sr_draft.dtype)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

        sample_x = grid_x.unsqueeze(0).expand(B, -1, -1) + flow[:, 0]
        sample_y = grid_y.unsqueeze(0).expand(B, -1, -1) + flow[:, 1]

        x_norm = 2.0 * sample_x / W - 1.0
        y_norm = 2.0 * sample_y / H - 1.0
        norm_grid = torch.stack([x_norm, y_norm], dim=-1)  # (B, H, W, 2)

        return F.grid_sample(
            sr_draft, norm_grid, mode="bilinear",
            padding_mode="border", align_corners=False,
        )

    def _forward(self, batch: GraphEntry) -> torch.Tensor:
        """Run v3's forward, then optionally warp SR into HR camera frame.

        v3 with ``sr_hr_refine=false`` writes the raw output to
        ``batch.sr_draft``. We keep that assignment untouched (OCR reads
        it) and return either the raw draft (inference — no flow on the
        batch) or the HR-aligned warp (training — ``batch.hr_flow``
        present).
        """
        sr_draft = super()._forward(batch)
        if hasattr(batch, "hr_flow") and batch.hr_flow is not None:
            return self._warp_to_hr_space(sr_draft, batch)
        return sr_draft
