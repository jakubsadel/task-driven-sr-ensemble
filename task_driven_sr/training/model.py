from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from srforge.models import Model

from task_driven_sr.training.parseq import FrozenPARSeq


def prepare_parseq_input(image: torch.Tensor) -> torch.Tensor:
    """Resize a BCHW SR image to PARSeq's 32×128 canvas without detaching it."""
    if image.ndim != 4 or image.shape[1] not in (1, 3):
        raise ValueError(f"Expected BCHW RGB/grayscale image, got {tuple(image.shape)}")
    if image.shape[1] == 1:
        image = image.repeat(1, 3, 1, 1)
    target_h, target_w = 32, 128
    scale = min(target_h / image.shape[-2], target_w / image.shape[-1])
    height = max(1, min(target_h, round(image.shape[-2] * scale)))
    width = max(1, min(target_w, round(image.shape[-1] * scale)))
    resized = F.interpolate(image, size=(height, width), mode="bilinear", align_corners=False)
    pad_h, pad_w = target_h - height, target_w - width
    return F.pad(
        resized,
        (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2),
        mode="replicate",
    ).sub(0.5).div(0.5)


class SRTrainingModel(Model):
    """SRForge Entry model around the public inference architectures."""

    def __init__(
        self,
        architecture: str,
        *,
        weights_path: str | None = None,
        pwc_weights_path: str | None = None,
        parseq_weights_path: str | None = None,
        use_ocr: bool = False,
        align_rams: bool = True,
        device: str = "cuda:0",
        rams_blocks: int = 12,
        sbf_mid_channels: int = 64,
        sbf_encoder_blocks: int = 40,
        fastmagnat_params: dict | None = None,
    ) -> None:
        super().__init__(name=str(architecture).lower())
        architecture = str(architecture).lower()
        self.architecture = architecture
        self.aligner = None
        if architecture == "rams":
            from task_driven_sr.inference.models.architectures.rams import RAMS

            self.sr = RAMS(
                scale_factor=2,
                t=9,
                c=3,
                num_feature_attn_blocks=int(rams_blocks),
                weights_path=weights_path,
                strict_load=True,
            )
            if align_rams:
                if not pwc_weights_path:
                    raise ValueError("pwc_weights_path is required when align_rams=true")
                from task_driven_sr.inference.models.backends.pwc_alignment import PWCSequenceAligner

                self.aligner = PWCSequenceAligner(Path(pwc_weights_path), device=device)
                if not self.aligner.available:
                    raise RuntimeError(self.aligner.error or "PWC alignment is unavailable")
        elif architecture == "sbfburst":
            if not pwc_weights_path:
                raise ValueError("SBFBurst requires pwc_weights_path")
            from task_driven_sr.inference.models.architectures.sbfburst import SBFBurstRGBx2

            self.sr = SBFBurstRGBx2(
                num_frames=9,
                in_channels=3,
                mid_channels=int(sbf_mid_channels),
                encoder_blocks=int(sbf_encoder_blocks),
                ref_index=0,
                clamp_output=False,
                flow_backend="pwc",
                flow_path=pwc_weights_path,
                flow_freeze=True,
                weights_path=weights_path,
                strict_load=True,
            )
        elif architecture == "fastmagnat":
            if not pwc_weights_path:
                raise ValueError("FastMagNAt requires pwc_weights_path")
            from task_driven_sr.inference.models.architectures.fastmagnat.model import OCRFastMagNAt

            self.sr = OCRFastMagNAt(
                scale=2, num_frames=9, registration="pwc", pwc_weights_path=pwc_weights_path,
                **(fastmagnat_params or {}),
            )
            if weights_path:
                state = torch.load(weights_path, map_location="cpu", weights_only=True)
                self.sr.load_state_dict(state, strict=True)
        else:
            raise ValueError(f"Unsupported architecture: {architecture}")

        self.ocr = None
        if use_ocr:
            if not parseq_weights_path:
                raise ValueError("parseq_weights_path is required when use_ocr=true")
            self.ocr = FrozenPARSeq(parseq_weights_path, decode_ar=False, refine_iters=0)

    def _forward(self, lrs: torch.Tensor):
        if self.architecture == "rams" and self.aligner is not None:
            lrs = torch.stack([self.aligner.warp_burst(burst, ref_index=4) for burst in lrs])
        sr = self.sr(lrs)
        if self.ocr is None:
            return sr
        return sr, self.ocr(prepare_parseq_input(sr))

    def train(self, mode: bool = True):
        super().train(mode)
        if hasattr(self.sr, "pwcnet"):
            self.sr.pwcnet.eval()
        if self.ocr is not None:
            self.ocr.eval()
        return self


__all__ = ["SRTrainingModel", "prepare_parseq_input"]
