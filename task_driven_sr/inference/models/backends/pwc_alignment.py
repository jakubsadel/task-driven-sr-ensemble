from __future__ import annotations

from pathlib import Path

import torch

from task_driven_sr.inference.data.xlpsr_burst import warp_sequence


class PWCSequenceAligner:
    def __init__(self, weights_path: Path, *, device: str = "auto") -> None:
        self.weights_path = Path(weights_path)
        self.model = None
        self.device = None
        self.torch = torch
        self.error: str | None = None
        if not self.weights_path.is_file():
            self.error = f"PWC weights not found: {self.weights_path}"
            return
        if device == "auto":
            resolved_device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            resolved_device = str(device)
        if not resolved_device.startswith("cuda"):
            self.error = "PWC alignment requires CUDA because the correlation backend is CUDA-only."
            return
        try:
            from task_driven_sr.inference.models.architectures.pwcnet import PWCNet
        except Exception as exc:
            self.error = f"Unable to import PWCNet: {exc}"
            return

        self.device = torch.device(resolved_device)
        try:
            model = PWCNet(load_pretrained=True, weights_path=str(self.weights_path)).to(self.device).eval()
        except Exception as exc:
            self.error = f"Unable to load PWCNet: {exc}"
            self.device = None
            return
        for parameter in model.parameters():
            parameter.requires_grad = False
        self.model = model

    @property
    def available(self) -> bool:
        return self.model is not None and self.device is not None

    def compute_flow_to_reference(self, lrs: torch.Tensor, *, ref_index: int) -> torch.Tensor:
        if not self.available:
            raise RuntimeError(self.error or "PWC alignment backend is unavailable.")
        if lrs.ndim != 4 or lrs.shape[1] != 3:
            raise ValueError(f"Expected lrs [N,3,H,W], got {tuple(lrs.shape)}")
        if not (0 <= ref_index < lrs.shape[0]):
            raise ValueError(f"Reference index {ref_index} out of range for burst length {lrs.shape[0]}")

        assert self.model is not None
        assert self.device is not None
        burst = lrs.detach().float().clamp(0.0, 1.0).to(self.device)
        flow = torch.zeros((burst.shape[0], 2, burst.shape[-2], burst.shape[-1]), device=self.device, dtype=torch.float32)
        if burst.shape[0] == 1:
            return flow.cpu()

        source_mask = torch.ones(burst.shape[0], dtype=torch.bool, device=self.device)
        source_mask[int(ref_index)] = False
        source = burst[source_mask]
        target = burst[int(ref_index) : int(ref_index) + 1].repeat(source.shape[0], 1, 1, 1).contiguous()
        with torch.inference_mode():
            flow[source_mask] = self.model(source, target)
        return flow.cpu()

    def warp_burst(self, lrs: torch.Tensor, *, ref_index: int) -> torch.Tensor:
        if not self.available:
            return lrs
        flow = self.compute_flow_to_reference(lrs, ref_index=ref_index).to(lrs.device)
        return warp_sequence(
            lrs=lrs,
            flow=flow,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )
