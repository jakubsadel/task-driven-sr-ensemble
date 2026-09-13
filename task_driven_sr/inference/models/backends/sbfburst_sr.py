from __future__ import annotations

from pathlib import Path

from PIL import Image

from task_driven_sr.inference.data.image_utils import tensor_chw_to_pil
from task_driven_sr.inference.data.xlpsr_burst import build_rams_burst, canonical_ref_first_indices
from task_driven_sr.inference.models.backends.sbfburst_specs import SBFBurstModelSpec


class SBFBurstSRBackend:
    def __init__(
        self,
        models_dir: Path,
        *,
        specs: tuple[SBFBurstModelSpec, ...],
        device: str = "auto",
        input_size: tuple[int, int] = (72, 32),
    ) -> None:
        self.models_dir = Path(models_dir)
        self.input_size = input_size
        self.target_hw = (int(input_size[1]), int(input_size[0]))
        self.specs = {spec.name: spec for spec in specs}
        self.models = {}
        self.torch = None
        self.device = None
        self.error: str | None = None

        import torch

        resolved_device = "cuda:0" if device == "auto" and torch.cuda.is_available() else "cpu" if device == "auto" else device
        torch_device = torch.device(resolved_device)
        if torch_device.type != "cuda":
            self.error = "SBFBurst PWC backend requires CUDA."
            return

        flow_path = self.models_dir / "pwc" / "pwcnet-network-default.pth"
        if not flow_path.is_file():
            self.error = f"Missing PWC weights: {flow_path}"
            return

        sbf_dir = self.models_dir / "sbfburst"
        model_cls = None
        for spec in specs:
            weights_path = sbf_dir / spec.weights_name
            if not weights_path.is_file():
                continue
            if model_cls is None:
                from task_driven_sr.inference.models.architectures.sbfburst import SBFBurstRGBx2

                model_cls = SBFBurstRGBx2
            model = model_cls(
                num_frames=spec.num_frames,
                in_channels=3,
                mid_channels=64,
                encoder_blocks=40,
                ref_index=0,
                clamp_output=False,
                sr_hr_refine=False,
                flow_backend="pwc",
                flow_path=flow_path,
                flow_freeze=True,
                weights_path=weights_path,
                strict_load=True,
            )
            model.to(torch_device).eval()
            for parameter in model.parameters():
                parameter.requires_grad = False
            self.models[spec.name] = model

        if not self.models:
            self.error = f"No SBFBurst weights found in {sbf_dir}"
            return

        self.torch = torch
        self.device = torch_device

    @property
    def available(self) -> bool:
        return bool(self.models) and self.torch is not None and self.device is not None

    def has_model(self, name: str) -> bool:
        return name in self.models

    def run(self, name: str, frame_paths: list[Path], *, start_index: int | None = None) -> Image.Image:
        if not self.available:
            raise RuntimeError(f"SBFBurst backend is unavailable: {self.error or 'model weights were not loaded'}")
        if name not in self.models:
            raise KeyError(f"SBFBurst model {name!r} was not loaded.")

        spec = self.specs[name]
        burst = build_rams_burst(
            frame_paths,
            start_index=start_index,
            num_frames=spec.num_frames,
            target_hw=self.target_hw,
            aligner=None,
        )
        order = canonical_ref_first_indices(length=spec.num_frames, ref_index=burst.lr_ref_index)

        torch = self.torch
        assert torch is not None
        with torch.inference_mode():
            tensor = burst.lrs[order].unsqueeze(0).float().to(self.device)
            output = self.models[name](tensor)[0].detach().cpu().clamp(0.0, 1.0).numpy()
        return tensor_chw_to_pil(output)
