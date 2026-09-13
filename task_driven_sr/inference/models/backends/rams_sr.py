from __future__ import annotations

from pathlib import Path

from PIL import Image

from task_driven_sr.inference.data.image_utils import tensor_chw_to_pil
from task_driven_sr.inference.data.xlpsr_burst import BurstAligner, build_rams_burst
from task_driven_sr.inference.utils.srforge_compat import ensure_typing_self

ensure_typing_self()

from task_driven_sr.inference.models.architectures.rams import RAMS


class RAMSSRBackend:
    def __init__(
        self,
        model_path: Path,
        *,
        device: str = "auto",
        input_size: tuple[int, int] = (72, 32),
        num_frames: int = 9,
        aligner: BurstAligner | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.input_size = input_size
        self.target_hw = (int(input_size[1]), int(input_size[0]))
        self.num_frames = int(num_frames)
        self.aligner = aligner
        self.model = None
        self.torch = None
        self.device = None
        if not self.model_path.is_file():
            return

        import torch

        resolved_device = "cuda:0" if device == "auto" and torch.cuda.is_available() else "cpu" if device == "auto" else device
        self.device = torch.device(resolved_device)
        model = RAMS(
            scale_factor=2,
            t=self.num_frames,
            c=3,
            weights_path=str(self.model_path),
            strict_load=True,
        )
        model.to(self.device).eval()
        for parameter in model.parameters():
            parameter.requires_grad = False
        self.model = model
        self.torch = torch

    @property
    def available(self) -> bool:
        return self.model is not None and self.torch is not None and self.device is not None

    def run(self, frame_paths: list[Path], *, start_index: int | None = None) -> Image.Image:
        if not self.available:
            raise RuntimeError("RAMS backend is unavailable because model weights were not loaded.")
        burst = build_rams_burst(
            frame_paths,
            start_index=start_index,
            num_frames=self.num_frames,
            target_hw=self.target_hw,
            aligner=self.aligner,
        )
        torch = self.torch
        assert torch is not None
        with torch.inference_mode():
            tensor = burst.lrs.unsqueeze(0).float().to(self.device)
            output = self.model(tensor)[0].detach().cpu().clamp(0.0, 1.0).numpy()
        return tensor_chw_to_pil(output)
