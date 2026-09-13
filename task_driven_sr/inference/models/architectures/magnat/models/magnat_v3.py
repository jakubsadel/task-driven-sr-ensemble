"""MagNAt v3 — online LR↔LR flow with co-trained PWC.

Same MagNAt architecture as v2 but the inter-burst flow that aligns LR
graph node positions is computed *inside* ``_forward`` by an embedded
PWC-Net. The PWC submodule is a regular ``nn.Module`` of the model, so
its parameters appear in ``trainable_params()``. PWC weights are loaded
from the deep-burst-sr default checkpoint at construction time.

The HR↔LR alignment path is unchanged from v2 — ``hr_pos`` is still
provided by ``AttachHrPosFromFlow`` from the cached HR flow.

Compared to v2:
- ``ShiftNodesByFlow`` is no longer needed in the preprocessing chain.
- ``flow_root`` on the dataset is no longer required.
- Forward step is ~30 % slower due to PWC.

Args (in addition to all v2 args):
    pwc_weights_path: Path to PWC checkpoint
        (``pwcnet-network-default.pth``). If ``None``, PWC starts from
        random init — typically not what you want.
    pwc_input_channels_repeat: Number of times to ``.expand`` a single-
        channel LR to fake an RGB input for PWC. Default 3.
    freeze_pwc: If True, PWC weights have ``requires_grad=False`` from
        construction. Default False. NOTE: setting True here at
        construction time means PWC params are *excluded from the
        optimizer*, which can break ``resume_from_checkpoint`` if the
        source run had ``freeze_pwc=False`` (param-group layout mismatch).
        For the resume-with-frozen-PWC scenario, leave this False here
        and freeze post-construction via the ``reset_pwc_on_resume``
        hook in ``train_magnat_v3.py``.
    sr_hr_refine: If True, the model runs a second HR-side pass with
        PWC-refined ``hr_pos`` (using ``_refine_hr_pos_from_sr`` to
        compute SR→HR flow on a detached pass-1 SR draft). Doubles
        the HR-side compute. Disable for inference / single-pass
        submission. Default False.
    cache_pwc_flow_lr: If True, ``_forward`` stashes the LR-LR flow
        tensor on ``batch.pwc_flow_lr`` (un-detached) so standalone
        Loss classes (:class:`PwcFlowSupervision`,
        :class:`PhotometricFlowConsistency`) can read it via the
        standard IO pattern and have their gradients reach PWC.
        Default False — costs nothing when no loss consumes it, but
        wastes ~tens of MB per batch when on without consumers.
    cache_lr_burst: If True, ``_forward`` stashes the per-(B, C, K, H, W)
        LR burst tensor on ``batch.lr_burst`` for
        :class:`PhotometricFlowConsistency` to warp. Same cost-vs-use
        rule as ``cache_pwc_flow_lr``.
    decouple_pwc_from_sr: If True, the flow tensor passed into
        ``_apply_flow_to_pos`` (and the ``residual`` returned by the
        second PWC call inside ``_refine_hr_pos_from_sr``) is detached.
        Effect: SR / OCR / codebook-supervision gradients can no
        longer reach PWC's parameters via ``batch.pos`` or pass-2
        ``batch.hr_pos``. Combined with ``cache_pwc_flow_lr=True``
        and one of the two PWC losses, this isolates PWC training to
        physical-flow signals only — preventing the ``igf7f9o1``-style
        SR-loss-driven drift to non-physical magic numbers. Default
        False (compatibility with old runs that intentionally relied
        on indirect PWC training via SR loss).

Modes of operation
------------------
The PWC-related flags interact. Three canonical modes:

**1. PWC frozen (current v5 fork default):** PWC stays at the
deep-burst-sr default weights, no gradient updates. Use when:
- v5's hierarchical block is being debugged and PWC stability is more
  important than fine-tuning to this dataset.
- Resuming from a run whose PWC had drifted (use the
  ``reset_pwc_on_resume`` config flag in ``train_magnat_v3.py`` to
  reload defaults post-resume).

::

    freeze_pwc:           false   # construction-time False to keep
                                  # optimizer param-groups consistent
                                  # with checkpointed runs
    cache_pwc_flow_lr:    false   # nothing reads it
    cache_lr_burst:       false   # nothing reads it
    decouple_pwc_from_sr: false   # irrelevant once PWC is frozen
                                  # (no params to update via either path)
    # YAML: reset_pwc_on_resume: true (top-level)
    # YAML: PwcFlowSupervision and PhotometricFlowConsistency commented out
    # YAML: EnsureZeroGtFlow transform commented out
    # YAML: synth datasets compute_gt_lr_flow: false

**2. PWC training mode — full physical-flow supervision:** PWC trains
*only* on the two physical-flow signals; SR / OCR / codebook losses
cannot corrupt it. Use this for any run that wants to fine-tune PWC
to license plates without repeating the ``igf7f9o1`` failure mode.

::

    freeze_pwc:           false
    cache_pwc_flow_lr:    true
    cache_lr_burst:       true
    decouple_pwc_from_sr: true    # 🔒 the critical flag
    # YAML: reset_pwc_on_resume: false (or omit) — keep checkpointed PWC
    # YAML: PwcFlowSupervision uncommented, weight ~0.1
    # YAML: PhotometricFlowConsistency uncommented, weight ~0.1
    # YAML: EnsureZeroGtFlow transform uncommented
    # YAML: synth datasets compute_gt_lr_flow: true

**3. PWC training mode — photometric-only:** Same as (2) but with
``PwcFlowSupervision``'s weight set to 0 (or the loss commented out)
+ ``compute_gt_lr_flow: false``. PWC trains purely from the warp-
consistency signal that fires on every batch (UFPR included). Useful
when synthetic GT is unavailable or considered noisy.

DO NOT mix:
- ``cache_pwc_flow_lr=True`` with ``decouple_pwc_from_sr=False``: PWC
  gets pulled by both the supervision losses AND the SR-loss path
  through ``batch.pos`` — the worst of both worlds, very likely to
  drift. This is the ``igf7f9o1`` corruption pattern.
- ``freeze_pwc=true`` at construction time when resuming from a
  checkpoint that had it ``False``: optimizer-state mismatch crashes
  the resume.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

from srforge.data import GraphEntry
from srforge.nn.graph.convert import graph_to_image2d_uneven
from srforge.registry import register_class

from task_driven_sr.inference.models.architectures.magnat.models.pwcnet import PWCNetFlowEstimator
from task_driven_sr.inference.models.architectures.magnat.models.magnat_v2 import MagNAt_v2


@register_class
class MagNAt_v3(MagNAt_v2):
    def __init__(
        self,
        *args,
        pwc_weights_path: Optional[str | Path] = None,
        pwc_input_channels_repeat: int = 3,
        freeze_pwc: bool = False,
        sr_hr_refine: bool = False,
        sr_hr_warp_loss: bool = False,
        cache_pwc_flow_lr: bool = False,
        cache_lr_burst: bool = False,
        decouple_pwc_from_sr: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        # Embed PWC as a submodule so its params appear in the optimizer.
        # Construct on CPU; sr-forge moves the whole model to GPU later.
        self.pwc = PWCNetFlowEstimator(
            weights_path=pwc_weights_path,
            device="cpu",
            freeze=freeze_pwc,
        )
        self.pwc_input_channels_repeat = int(pwc_input_channels_repeat)
        self.sr_hr_refine = bool(sr_hr_refine)
        # Warp-at-loss alternative to ``sr_hr_refine``. When True, runs a
        # single forward pass at default ``hr_pos``, then computes
        # ``flow = pwc(hr, sr.detach())`` and backward-warps ``sr`` using that
        # flow → stashes the result on ``batch.sr_aligned``. Per-pixel losses
        # read ``sr_aligned`` (PWC-aligned to HR) while ``sr`` itself is the
        # un-warped output (= what inference produces; preserves train/test
        # parity). PWC frozen, gradient flows through ``sr`` via grid_sample.
        # Mutually exclusive with ``sr_hr_refine`` — the two solve the same
        # alignment problem with different speed/parity tradeoffs.
        self.sr_hr_warp_loss = bool(sr_hr_warp_loss)
        if self.sr_hr_refine and self.sr_hr_warp_loss:
            raise ValueError(
                "sr_hr_refine and sr_hr_warp_loss are mutually exclusive — "
                "they solve the same SR↔HR alignment problem with different "
                "approaches. Pick one."
            )
        # Stash flow / LR burst on the batch so standalone Loss classes
        # can consume them via the standard IO pattern (no model ref
        # walking, no side channels). Both off by default — only flip
        # True when a downstream loss actually reads them, otherwise the
        # tensors are dead weight.
        self.cache_pwc_flow_lr = bool(cache_pwc_flow_lr)
        self.cache_lr_burst = bool(cache_lr_burst)
        # When True, the flow tensor passed into ``_apply_flow_to_pos``
        # is detached. Effect: SR-pixel-loss gradients can no longer
        # reach PWC's parameters through ``batch.pos`` (the corruption
        # path that turned igf7f9o1's PWC into magic numbers). Flow
        # cached on the batch (``cache_pwc_flow_lr=True``) is the
        # un-detached tensor, so PWC supervision / photometric losses
        # are the only signals that can update PWC.
        self.decouple_pwc_from_sr = bool(decouple_pwc_from_sr)

    # -------- helpers --------------------------------------------------

    def _estimate_lr_flow(self, tensor_x: torch.Tensor) -> torch.Tensor:
        """Compute LR↔LR flow with PWC for every (b, k) view pair.

        Args:
            tensor_x: ``(B, C, K, H, W)`` LR burst.

        Returns:
            flow: ``(B, K, 2, H, W)`` — flow[:, 0] is identically zero
            (the reference matches itself). For k > 0, flow[:, k] is
            from LR_ref to LR_k (i.e. backward-warp convention: at
            ref pixel (y, x), the matching LR_k pixel is at
            (y + fy, x + fx)).
        """
        B, C, K, H, W = tensor_x.shape

        # Move view dim to position 1 so we can flatten (B, K) into batch.
        bk = tensor_x.permute(0, 2, 1, 3, 4).contiguous()  # (B, K, C, H, W)

        # Reference is repeated K-1 times so we can do one PWC call per (b, k>0).
        ref = bk[:, 0:1].expand(-1, K - 1, -1, -1, -1).reshape(B * (K - 1), C, H, W)
        src = bk[:, 1:].reshape(B * (K - 1), C, H, W)

        # Expand single-channel luminance to 3 channels for PWC's RGB encoder.
        if ref.shape[1] != self.pwc_input_channels_repeat:
            ref = ref.expand(-1, self.pwc_input_channels_repeat, -1, -1)
            src = src.expand(-1, self.pwc_input_channels_repeat, -1, -1)

        # PWC.forward respects requires_grad on its parameters.
        flow_kn1 = self.pwc(ref, src)  # (B*(K-1), 2, H, W)
        flow_kn1 = flow_kn1.view(B, K - 1, 2, H, W)
        flow_zero = flow_kn1.new_zeros(B, 1, 2, H, W)
        flow = torch.cat([flow_zero, flow_kn1], dim=1)  # (B, K, 2, H, W)
        # Caching is now done on the BATCH (in _forward) so standalone
        # Loss classes can consume via standard IO. The legacy
        # ``self._last_pwc_flow_lr`` is kept for any older code paths /
        # observers that still walk the model ref; we update it under
        # the same flag so it can be turned off cleanly.
        if self.cache_pwc_flow_lr:
            self._last_pwc_flow_lr = flow
        return flow

    @staticmethod
    def _apply_flow_to_pos(
        batch: GraphEntry,
        flow: torch.Tensor,
        nonpadded_bkhw: Optional[torch.Tensor] = None,
    ) -> None:
        """Mutate ``batch.pos`` in place with shifts derived from ``flow``.

        Mirrors the maths of ``transforms.graph_flow.ShiftNodesByFlow``:
        ``pos`` is laid out ``(K*H*W, 2)`` view-major (per graph), then
        concatenated across graphs by PyG, giving total length
        ``sum_b K*H*W``. Pos columns are ``(y, x)`` in image-down coords.
        Shift is ``(-fy, -fx)`` — moves LR-k nodes back to the ref frame.

        When a batch mixes samples with different real K (e.g. UFPR K=5
        and synthetic K=10), ``graph_to_image2d_uneven`` pads each
        sample's ``tensor_x`` to ``K_max`` with zeros and reports a
        ``(B, K_max, H, W)`` mask indicating which slots carry real
        content. PWC runs on the padded tensor (extra compute, no crash);
        here we drop the flow values for padded slots so the remaining
        ``shift`` entries line up with ``batch.pos``.
        """
        B, K, _, H, W = flow.shape
        # (B, K, 2, H, W) -> (B, K, H, W, 2) -> flat (total_valid, 2)
        # Channel 0 of flow = fx, channel 1 = fy (PWC convention).
        fx = flow[:, :, 0]  # (B, K, H, W)
        fy = flow[:, :, 1]
        shift = torch.stack([-fy, -fx], dim=-1)  # (B, K, H, W, 2) as (-fy, -fx)
        if nonpadded_bkhw is not None:
            shift = shift[nonpadded_bkhw]        # (total_real, 2)
        else:
            shift = shift.reshape(B * K * H * W, 2)
        if shift.shape[0] != batch.pos.shape[0]:
            raise ValueError(
                f"flow shift length {shift.shape[0]} != pos length "
                f"{batch.pos.shape[0]} (B={B}, K={K}, H={H}, W={W})"
            )
        # Defensive clamp: PWC can produce extreme / NaN flows on
        # pathological batches, which propagate to NaN positions →
        # ``radius_graph(loop=True)`` then silently fails to register
        # self-loops for those nodes (NaN comparisons return False),
        # producing an off-by-N edge_index that crashes downstream
        # SplineGat/EdgeAttention layers (which re-add the missing
        # self-loops internally, breaking the count match).
        # Tightened clamp (was max(H, W); now max(H, W) // 4) after the
        # ±H clamp wasn't enough — symptom was off-by-3 → off-by-33,
        # so more nodes were drifting beyond ranges where
        # radius_graph behaves robustly. Real PWC flow is typically
        # < 10 LR-px so this is still very permissive.
        max_shift = max(1.0, float(max(H, W)) / 4.0)
        shift = torch.nan_to_num(
            shift, nan=0.0, posinf=max_shift, neginf=-max_shift,
        ).clamp(-max_shift, max_shift)
        new_pos = batch.pos + shift.to(batch.pos.dtype)
        # Also clamp the resulting positions to a generous canvas-aligned
        # bounding box so even a degenerate combination of valid shifts +
        # already-far-from-grid pos can't blow up.
        # Out-of-place clamp via stack — slice-assign would be in-place
        # and break PWC's autograd graph (RuntimeError: variable modified
        # by inplace operation, AsStridedBackward0).
        batch.pos = torch.stack([
            new_pos[:, 0].clamp(-max_shift, H - 1 + max_shift),
            new_pos[:, 1].clamp(-max_shift, W - 1 + max_shift),
        ], dim=-1)

    def _refine_hr_pos_from_sr(
        self,
        batch: GraphEntry,
        sr_draft: torch.Tensor,
        hr_pos_default: torch.Tensor,
    ) -> torch.Tensor:
        """Compute refined ``hr_pos`` from a PWC SR→HR residual flow.

        PWC convention: ``pwc(ref, src)`` returns flow such that ref pixel
        (y, x) matches src pixel (y+fy, x+fx). We call
        ``pwc(hr, sr_draft)``: at HR pixel (y, x), the content currently lives
        at SR (y+fy, x+fx). To make the generator output that content at HR
        (y, x) on the next pass, we set
        ``hr_pos[y, x] += (fy / scale, fx / scale)`` — because
        ``hr_pos`` is laid out (y, x) and is expressed in LR-coord units.

        The residual is computed on ``sr_draft.detach()`` so gradients do not
        flow back through pass 1.
        """
        num_graphs = batch.num_graphs
        _, _, H_hr, W_hr = sr_draft.shape
        hr_image = batch.hr.view(num_graphs, self.in_channels, H_hr, W_hr)

        sr_pwc = sr_draft.detach()
        if sr_pwc.shape[1] != self.pwc_input_channels_repeat:
            sr_pwc = sr_pwc.expand(-1, self.pwc_input_channels_repeat, -1, -1)
            hr_pwc = hr_image.expand(-1, self.pwc_input_channels_repeat, -1, -1)
        else:
            hr_pwc = hr_image

        # (B, 2, H_hr, W_hr) — channel 0 = fx, channel 1 = fy.
        residual = self.pwc(hr_pwc, sr_pwc)
        # decouple_pwc_from_sr also blocks PWC training via this second
        # PWC call. PWC's inputs are already detached (sr_pwc above and
        # hr_pwc from the dataset), but its OUTPUT feeds hr_pos which
        # feeds pass-2 SR which feeds SR loss — gradient reaches PWC
        # params via residual. Detach here too when the toggle is on,
        # so the only gradient signals on PWC are PwcFlowSupervision
        # and PhotometricFlowConsistency.
        if getattr(self, "decouple_pwc_from_sr", False):
            residual = residual.detach()

        # Gather the per-valid-hr-node residual using hr_flat_idx + hr_count.
        residual_flat = residual.view(num_graphs, 2, H_hr * W_hr).permute(0, 2, 1)
        hr_count = batch.hr_count.long().view(-1)
        hr_batch_idx = torch.arange(
            num_graphs, device=residual.device
        ).repeat_interleave(hr_count)
        hr_flat_idx = batch.hr_flat_idx.long()
        residual_at_nodes = residual_flat[hr_batch_idx, hr_flat_idx]  # (N_valid, 2)

        fx = residual_at_nodes[:, 0]
        fy = residual_at_nodes[:, 1]
        # pos is (y, x); divide by scale to convert HR-px shift → LR-coord shift.
        shift = torch.stack([fy, fx], dim=-1) / self.scale
        return hr_pos_default + shift.to(hr_pos_default.dtype)

    def _warp_sr_to_hr(
        self,
        batch: GraphEntry,
        sr: torch.Tensor,
    ) -> torch.Tensor:
        """Backward-warp ``sr`` so it aligns with HR using a frozen-PWC flow.

        PWC convention: ``pwc(hr, sr.detach())`` returns flow such that at HR
        pixel (y, x), the matching SR pixel is at (y + fy, x + fx). The
        backward warp samples ``sr`` at those shifted positions, producing
        ``sr_aligned`` whose layout matches HR. Loss = |sr_aligned - hr|
        compares values at the same physical location.

        ``sr`` is NOT detached — gradient flows from the loss back to the
        generator via ``grid_sample``'s bilinear backward. PWC itself runs
        on detached ``sr`` so its frozen weights stay isolated; flow has no
        gradient path.
        """
        num_graphs = batch.num_graphs
        B, C, H_hr, W_hr = sr.shape
        hr_image = batch.hr.view(num_graphs, self.in_channels, H_hr, W_hr)

        # Match channel count for PWC's RGB input.
        sr_pwc = sr.detach()
        if sr_pwc.shape[1] != self.pwc_input_channels_repeat:
            sr_pwc = sr_pwc.expand(-1, self.pwc_input_channels_repeat, -1, -1)
            hr_pwc = hr_image.expand(-1, self.pwc_input_channels_repeat, -1, -1)
        else:
            hr_pwc = hr_image
        # (B, 2, H_hr, W_hr); ch0=fx, ch1=fy. PWC frozen → no grad here.
        flow = self.pwc(hr_pwc, sr_pwc).detach()

        # Build a normalised sample grid for ``F.grid_sample``. Pixel-centre
        # convention matches ``visualize_pwc_warping.py`` and the existing
        # PhotometricFlowConsistency loss.
        device, dtype = sr.device, sr.dtype
        ys = torch.linspace(0.5, H_hr - 0.5, H_hr, device=device, dtype=dtype)
        xs = torch.linspace(0.5, W_hr - 0.5, W_hr, device=device, dtype=dtype)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        base = torch.stack([grid_x, grid_y], dim=0).unsqueeze(0).expand(B, -1, -1, -1)
        sample = base + flow.to(dtype)
        x_norm = 2.0 * sample[:, 0] / W_hr - 1.0
        y_norm = 2.0 * sample[:, 1] / H_hr - 1.0
        norm_grid = torch.stack([x_norm, y_norm], dim=-1)
        return F.grid_sample(
            sr, norm_grid, mode="bilinear",
            padding_mode="border", align_corners=False,
        )

    # -------- forward --------------------------------------------------

    def _forward(self, batch: GraphEntry):
        tensor_x, nonpadded_pixels = graph_to_image2d_uneven(batch)

        # ---- online LR-LR flow + pos shift ----
        flow = self._estimate_lr_flow(tensor_x)  # (B, K, 2, H, W)
        # Per-pixel, per-frame validity mask derived from the
        # ``graph_to_image2d_uneven`` pad. Channel dim is the same for
        # all channels of the same frame, so we take channel 0 to get
        # the (B, K, H, W) mask that matches ``flow``'s spatial shape.
        nonpadded_bkhw = nonpadded_pixels[:, 0]
        # Stash on batch so standalone Loss classes (PwcFlowSupervision,
        # PhotometricFlowConsistency) can read via standard IO. Both
        # gated by a flag — only stash what's actually consumed.
        # ``k_valid_mask`` is the per-sample, per-frame validity mask
        # ``(B, K_max)`` — needed by the PWC losses to skip ELP samples'
        # zero-padded K slots. Derived from ``nonpadded_bkhw``: a frame
        # slot is real iff at least one spatial pixel is non-padded.
        if self.cache_pwc_flow_lr or self.cache_lr_burst:
            batch.k_valid_mask = (
                nonpadded_bkhw.any(dim=(-2, -1)).to(dtype=flow.dtype)
            )
        if self.cache_pwc_flow_lr:
            batch.pwc_flow_lr = flow                           # un-detached → grad reaches PWC
        if self.cache_lr_burst:
            batch.lr_burst = tensor_x                          # for photometric warp
        # ``decouple_pwc_from_sr`` detaches flow on the pos-shift path so
        # SR pixel loss can't drive PWC's parameters through batch.pos
        # (the ``igf7f9o1`` corruption mode). Cached flow on the batch
        # remains un-detached, so supervision / photometric losses still
        # reach PWC.
        flow_for_pos = flow.detach() if self.decouple_pwc_from_sr else flow
        self._apply_flow_to_pos(batch, flow_for_pos, nonpadded_bkhw=nonpadded_bkhw)

        # LR-side pipeline (runs once; features reused across passes).
        x = self._lr_encode_and_process(batch, tensor_x, nonpadded_pixels)

        # SR↔HR alignment branches:
        #   sr_hr_refine=True       → two-pass: PWC refines hr_pos, model rerenders
        #   sr_hr_warp_loss=True    → single-pass: PWC warps SR at loss time
        #   neither                 → single-pass, no alignment (legacy)
        # Both alignment branches require HR in the batch; at inference HR
        # is absent so they short-circuit to the no-alignment path.
        has_hr = "hr" in batch and batch.hr is not None
        if not has_hr or (not self.sr_hr_refine and not self.sr_hr_warp_loss):
            sr = self._upscale_and_finalize(batch, x, tensor_x)
            # Single pass: draft == final. Expose both on the batch so the
            # wrapper can route OCR/pixel losses uniformly.
            batch.sr_draft = sr
            return sr

        if self.sr_hr_warp_loss:
            # Single forward pass at default hr_pos — same SR the model would
            # produce at inference. PWC then warps ``sr`` to align with HR
            # for per-pixel losses; the returned ``sr`` itself is un-warped
            # so D / OCR / inference all see the model's natural output.
            sr = self._upscale_and_finalize(batch, x, tensor_x)
            batch.sr_aligned = self._warp_sr_to_hr(batch, sr)
            batch.sr_draft = sr
            return sr

        # Pass 1: draft SR at default hr_pos — also used directly for OCR CE
        # (LR_ref-aligned, matches what the model produces at true inference
        # where sr_hr_refine is skipped). Grad flows through it so OCR can
        # update G. This doubles pass-1 memory vs the old no_grad version.
        hr_pos_default = batch.hr_pos
        sr_draft = self._upscale_and_finalize(batch, x, tensor_x)

        # Pass 2: rerun HR-side with PWC-refined hr_pos (uses detached draft
        # for the flow estimation so PWC's gradient path comes only from
        # pass 2's dependency on hr_pos).
        batch.hr_pos = self._refine_hr_pos_from_sr(batch, sr_draft.detach(), hr_pos_default)
        sr_final = self._upscale_and_finalize(batch, x, tensor_x)
        # Restore ``batch.hr_pos`` to a detached default so the batch object
        # the runner passes to observers does not carry the PWC backward
        # graph. ``sr_final`` already holds the graph it needs for backward.
        batch.hr_pos = hr_pos_default.detach()
        batch.sr_draft = sr_draft
        return sr_final
