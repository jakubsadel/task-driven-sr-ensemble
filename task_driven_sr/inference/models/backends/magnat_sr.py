from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from PIL import Image

from task_driven_sr.inference.data.image_utils import tensor_chw_to_pil
from task_driven_sr.inference.data.xlpsr_burst import fit_array_to_xlpsr_canvas, load_rgb_array
from task_driven_sr.inference.models.backends.magnat_modes import MAGNAT_FIXED_CANVAS_INPUT_MODE, MAGNAT_INPUT_MODES, MAGNAT_NATIVE_INPUT_MODE
from task_driven_sr.inference.utils.srforge_compat import ensure_typing_self

ensure_typing_self()


def _load_sr_state(ckpt_path: Path, prefix: str) -> dict:
    import torch

    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = raw
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise RuntimeError(f"Unexpected checkpoint payload in {ckpt_path}: {type(raw).__name__}")
    if prefix:
        kept = {key[len(prefix) :]: value for key, value in state.items() if key.startswith(prefix)}
        if kept:
            return kept
    return state


def _prepare_magnat_sequence_frames(
    frame_paths: list[Path],
    sequence_dir: Path,
    *,
    input_mode: str = MAGNAT_NATIVE_INPUT_MODE,
    target_hw: tuple[int, int] = (32, 72),
) -> None:
    if input_mode not in MAGNAT_INPUT_MODES:
        raise ValueError(f"Unsupported MagNAt input_mode={input_mode!r}; expected one of {MAGNAT_INPUT_MODES!r}.")
    sequence_dir.mkdir(parents=True, exist_ok=True)
    for index, frame_path in enumerate(frame_paths):
        output_path = sequence_dir / f"img_{index:02d}.png"
        if input_mode == MAGNAT_NATIVE_INPUT_MODE:
            shutil.copyfile(frame_path, output_path)
            continue
        image = fit_array_to_xlpsr_canvas(load_rgb_array(frame_path), target_hw=target_hw)
        Image.fromarray(image, mode="RGB").save(output_path)


class MagNAtSRBackend:
    def __init__(
        self,
        models_dir: Path,
        *,
        device: str = "auto",
        checkpoint_name: str = "MagNAtV3WithRecognizer_last.pth",
        scale: int = 2,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.checkpoint_path = self.models_dir / "magnat" / checkpoint_name
        self.scale = int(scale)
        self.model = None
        self.torch = None
        self.device = None
        self.error: str | None = None

        if not self.checkpoint_path.is_file():
            self.error = f"Missing MagNAt checkpoint: {self.checkpoint_path}"
            return

        pwc_path = self.models_dir / "pwc" / "pwcnet-network-default.pth"
        if not pwc_path.is_file():
            self.error = f"Missing PWC weights: {pwc_path}"
            return

        try:
            import torch
            from task_driven_sr.inference.models.architectures.magnat.models.magnat_v5 import MagNAt_v5
        except Exception as exc:
            self.error = f"MagNAt imports unavailable: {exc}"
            return

        resolved_device = "cuda:0" if device == "auto" and torch.cuda.is_available() else "cpu" if device == "auto" else device
        torch_device = torch.device(resolved_device)
        if torch_device.type != "cuda":
            self.error = "MagNAt backend requires CUDA."
            return

        try:
            model = MagNAt_v5(
                in_channels=3,
                scale=self.scale,
                d=56,
                s=16,
                processing_layers=4,
                attention_heads=1,
                radius=1.0,
                edge_dropout=0.1,
                hr_pos_k=6,
                hr_pos_edge_scale=1.0,
                remove_masked=True,
                pwc_weights_path=pwc_path,
                pwc_input_channels_repeat=3,
                freeze_pwc=False,
                cache_pwc_flow_lr=True,
                cache_lr_burst=True,
                decouple_pwc_from_sr=True,
                sr_hr_refine=False,
                codebook_size=37,
                num_frames_sigma=1,
                gauss_sigma_init=1.0,
                n_pool_layers=1,
                pool_method="grid",
                coarse_conv_layers=2,
                coarse_heads=1,
                coarse_knn_k=8,
                fourier_bands=6,
                grid_cells_h=6,
                grid_cells_w=12,
            )
            model.set_io({"inputs": {"batch": "lrs"}, "outputs": "sr"})
            state = _load_sr_state(self.checkpoint_path, prefix="generator.")
            missing, unexpected = model.load_state_dict(state, strict=False)
            # The original checkpoint predates this non-trainable buffer.
            missing_required = set(missing) - {"codebook.log_inv_temperature"}
            if missing_required or unexpected:
                raise RuntimeError(
                    f"Incompatible MagNAt state: missing={sorted(missing_required)}, "
                    f"unexpected={unexpected}"
                )
            model.to(torch_device).eval()
            for parameter in model.parameters():
                parameter.requires_grad = False
        except Exception as exc:
            self.error = f"MagNAt init failed: {exc}"
            return

        self.model = model
        self.torch = torch
        self.device = torch_device
        self.missing_keys = tuple(missing)

    @property
    def available(self) -> bool:
        return self.model is not None and self.torch is not None and self.device is not None

    def run(
        self,
        frame_paths: list[Path],
        *,
        input_mode: str = MAGNAT_NATIVE_INPUT_MODE,
    ) -> Image.Image:
        if not self.available:
            raise RuntimeError(f"MagNAt backend is unavailable: {self.error or 'model was not loaded'}")
        if not frame_paths:
            raise ValueError("Cannot run MagNAt on an empty frame list.")

        import torch
        from srforge.transform.data import Divide, ToFloat
        from srforge.transform.entry import RemoveFields, SetLeading
        from srforge.transform.graph import MultiImageToGraphEntry
        from torch_geometric.loader import DataLoader as PyGDataLoader
        from task_driven_sr.inference.models.architectures.magnat.data.challenge_cropped import ChallengeDevCroppedDataset
        from task_driven_sr.inference.models.architectures.magnat.data.transforms import AttachDefaultHrPos, BuildLrNodeMask

        with tempfile.TemporaryDirectory(prefix="magnat_sequence_") as tmpdir:
            tmp_root = Path(tmpdir)
            sequence_dir = tmp_root / "seq_000"
            _prepare_magnat_sequence_frames(frame_paths, sequence_dir, input_mode=input_mode)
            (tmp_root / "all_sequences.csv").write_text("sequence_id\nseq_000\n", encoding="utf-8")

            transforms = [
                ToFloat().set_io({"inputs": [{"image": "lrs"}, {"image": "lr_ref"}]}),
                Divide(value=255.0).set_io({"inputs": [{"image": "lrs"}, {"image": "lr_ref"}]}),
                SetLeading(idx=0, lrs_key="lrs", leading_key="leading"),
                MultiImageToGraphEntry(nodes_key="lrs"),
                BuildLrNodeMask(mask_key="lr_valid_masks", out_key="lr_masks", remove_input=True),
                AttachDefaultHrPos(hr_shape_source_key="hr_valid_mask", hr_valid_mask_key="hr_valid_mask", scale=self.scale),
                RemoveFields(field_key="lrs_org"),
            ]
            dataset = ChallengeDevCroppedDataset(
                root=tmp_root,
                frame_globs=("img_*.png",),
                use_all_sequences_csv=True,
                pad_to_max_frame_shape=input_mode == MAGNAT_NATIVE_INPUT_MODE,
                for_training=False,
                scale=self.scale,
                transforms=transforms,
            )
            loader = PyGDataLoader(dataset, batch_size=1, num_workers=0)
            batch = next(iter(loader)).to(self.device)
            assert self.model is not None
            with torch.inference_mode():
                self.model(batch)
                sr = batch["sr"][0].detach().cpu().clamp(0.0, 1.0).numpy()
        return tensor_chw_to_pil(sr)
