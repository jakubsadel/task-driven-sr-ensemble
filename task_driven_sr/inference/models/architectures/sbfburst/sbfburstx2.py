from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.utils import _pair
from torchvision.ops import deform_conv2d

from task_driven_sr.inference.models.architectures.pwcnet import PWCNet


def _resolve_optional_path(path: Optional[str | Path]) -> Optional[Path]:
    if path is None:
        return None
    resolved = Path(path).expanduser()
    if not resolved.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {resolved}")
    return resolved


def _extract_state_dict(raw_state: dict) -> dict:
    if not isinstance(raw_state, dict):
        raise TypeError(f"Expected checkpoint dict, got {type(raw_state)}")

    candidate = raw_state
    for key in ("state_dict", "model_state_dict", "model", "net"):
        value = candidate.get(key)
        if isinstance(value, dict):
            candidate = value
            break

    cleaned = {}
    for key, value in candidate.items():
        new_key = key
        for prefix in ("_orig_mod.", "module.", "model.", "net."):
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix) :]
        cleaned[new_key] = value
    return cleaned


def default_init_weights(module: nn.Module, scale: float = 1.0) -> None:
    for child in module.modules():
        if isinstance(child, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(child.weight, a=0, mode="fan_in")
            child.weight.data *= float(scale)
            if child.bias is not None:
                nn.init.constant_(child.bias, 0)
        elif isinstance(child, nn.modules.batchnorm._BatchNorm):
            if child.weight is not None:
                nn.init.constant_(child.weight, 1)
            if child.bias is not None:
                nn.init.constant_(child.bias, 0)


def make_layer(block, num_blocks: int, **kwargs) -> nn.Sequential:
    return nn.Sequential(*[block(**kwargs) for _ in range(int(num_blocks))])


class ResidualBlockNoBN(nn.Module):
    def __init__(self, mid_channels: int = 64, res_scale: float = 1.0) -> None:
        super().__init__()
        self.res_scale = float(res_scale)
        self.conv1 = nn.Conv2d(mid_channels, mid_channels, 3, 1, 1, bias=True)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, 3, 1, 1, bias=True)
        self.relu = nn.ReLU(inplace=True)
        if self.res_scale == 1.0:
            self.init_weights()

    def init_weights(self) -> None:
        for module in (self.conv1, self.conv2):
            default_init_weights(module, 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.conv2(self.relu(self.conv1(x)))
        return identity + out * self.res_scale


class ResidualBlocksWithInputConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int = 64, num_blocks: int = 30) -> None:
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=True),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            make_layer(ResidualBlockNoBN, num_blocks, mid_channels=out_channels),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.main(feat)


class PixelShufflePack(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, scale_factor: int, upsample_kernel: int) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.scale_factor = int(scale_factor)
        self.upsample_kernel = int(upsample_kernel)
        self.upsample_conv = nn.Conv2d(
            self.in_channels,
            self.out_channels * self.scale_factor * self.scale_factor,
            self.upsample_kernel,
            padding=(self.upsample_kernel - 1) // 2,
        )
        self.init_weights()

    def init_weights(self) -> None:
        default_init_weights(self, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.pixel_shuffle(self.upsample_conv(x), self.scale_factor)


def get_activation(activation: str, activation_params=None, num_channels=None):
    activation_params = activation_params or {}
    if activation == "relu":
        return nn.ReLU(inplace=True)
    if activation == "sigmoid":
        return nn.Sigmoid()
    if activation == "lrelu":
        return nn.LeakyReLU(negative_slope=activation_params.get("negative_slope", 0.1), inplace=True)
    if activation == "tanh":
        return nn.Tanh()
    if activation == "prelu":
        return nn.PReLU(num_parameters=num_channels)
    if activation == "none":
        return None
    raise ValueError(f"Unknown activation {activation!r}")


def conv_block(
    in_planes: int,
    out_planes: int,
    kernel_size: int = 3,
    stride: int = 1,
    padding: int = 1,
    dilation: int = 1,
    bias: bool = True,
    batch_norm: bool = False,
    activation: str = "relu",
    padding_mode: str = "zeros",
    activation_params=None,
) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.Conv2d(
            in_planes,
            out_planes,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=bias,
            padding_mode=padding_mode,
        )
    ]
    if batch_norm:
        layers.append(nn.BatchNorm2d(out_planes))
    activation_layer = get_activation(activation, activation_params, num_channels=out_planes)
    if activation_layer is not None:
        layers.append(activation_layer)
    return nn.Sequential(*layers)


class ResBlock(nn.Module):
    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample=None,
        dilation: int = 1,
        batch_norm: bool = False,
        activation: str = "relu",
        padding_mode: str = "zeros",
        attention: str = "none",
    ) -> None:
        super().__init__()
        if attention != "none":
            raise ValueError(f"Unsupported attention {attention!r}")
        self.conv1 = conv_block(
            inplanes,
            planes,
            kernel_size=3,
            padding=1,
            stride=stride,
            dilation=dilation,
            batch_norm=batch_norm,
            activation=activation,
            padding_mode=padding_mode,
        )
        self.conv2 = conv_block(
            planes,
            planes,
            kernel_size=3,
            padding=1,
            dilation=dilation,
            batch_norm=batch_norm,
            activation="none",
            padding_mode=padding_mode,
        )
        self.downsample = downsample
        self.activation = get_activation(activation, num_channels=planes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.conv2(self.conv1(x))
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        return self.activation(out)


class WeightedSum(nn.Module):
    def __init__(
        self,
        input_dim: int,
        offset_feat_dim: int,
        num_offset_feat_extractor_res: int = 1,
        num_weight_predictor_res: int = 1,
        use_offset: bool = True,
        offset_modulo=None,
        ref_offset_noise: float = 0.0,
        softmax: bool = True,
        use_base_frame: bool = False,
        use_bn: bool = False,
        activation: str = "lrelu",
    ) -> None:
        super().__init__()
        self.use_offset = bool(use_offset)
        self.offset_modulo = offset_modulo
        self.ref_offset_noise = float(ref_offset_noise)
        self.softmax = bool(softmax)
        self.use_base_frame = bool(use_base_frame)

        offset_feat_extractor: list[nn.Module] = [
            conv_block(2, offset_feat_dim, 3, stride=1, padding=1, batch_norm=use_bn, activation=activation)
        ]
        for _ in range(num_offset_feat_extractor_res):
            offset_feat_extractor.append(
                ResBlock(offset_feat_dim, offset_feat_dim, stride=1, batch_norm=use_bn, activation=activation)
            )
        self.offset_feat_extractor = nn.Sequential(*offset_feat_extractor)

        weight_predictor: list[nn.Module] = [
            conv_block(
                input_dim * 2 + offset_feat_dim * self.use_offset,
                2 * input_dim,
                3,
                stride=1,
                padding=1,
                batch_norm=use_bn,
                activation=activation,
            )
        ]
        for _ in range(num_weight_predictor_res):
            weight_predictor.append(
                ResBlock(2 * input_dim, 2 * input_dim, stride=1, batch_norm=use_bn, activation=activation)
            )
        weight_predictor.append(
            conv_block(2 * input_dim, input_dim, 3, stride=1, padding=1, batch_norm=use_bn, activation="none")
        )
        self.weight_predictor = nn.Sequential(*weight_predictor)

    def forward(self, x: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        ref_feat = x["ref_feat"]
        oth_feat = x["oth_feat"]
        offsets = x["offsets"]
        if ref_feat.shape[1] != 1:
            ref_feat = ref_feat[:, :1].contiguous()

        shape = ref_feat.shape
        all_feat = torch.cat((ref_feat, oth_feat), dim=1)
        if self.use_base_frame:
            base_feat_proj = all_feat[:, :1].contiguous()
        else:
            base_feat_proj = all_feat.mean(dim=1, keepdim=True)

        feat_diff_proj = all_feat - base_feat_proj
        feat_diff_proj = feat_diff_proj.view(-1, *feat_diff_proj.shape[-3:])
        base_feat_proj = base_feat_proj.expand(-1, all_feat.shape[1], -1, -1, -1).contiguous().view(
            -1, *base_feat_proj.shape[-3:]
        )
        weight_pred_in = [base_feat_proj, feat_diff_proj]

        if self.use_offset:
            if self.ref_offset_noise > 0.0:
                offsets_base = (
                    torch.rand((shape[0], 1, 2, *shape[-2:]), device=ref_feat.device).float()
                    * 2
                    * self.ref_offset_noise
                    - self.ref_offset_noise
                )
            else:
                offsets_base = torch.zeros((shape[0], 1, 2, *shape[-2:]), device=ref_feat.device).float()
            offsets_all = torch.cat((offsets_base, offsets), dim=1).view(-1, *offsets.shape[-3:])
            if self.offset_modulo is not None:
                offsets_all = offsets_all % self.offset_modulo
            weight_pred_in.append(self.offset_feat_extractor(offsets_all))

        weights = self.weight_predictor(torch.cat(weight_pred_in, dim=1))
        weights = weights.view(shape[0], -1, *weights.shape[-3:])
        if self.softmax:
            weights_norm = F.softmax(weights, dim=1)
        else:
            weights_norm = F.relu(weights)
            weights_norm = weights_norm / (weights_norm.sum(dim=1, keepdim=True) + 1e-12)
        return {"fused_enc": (all_feat * weights_norm).sum(dim=1), "fusion_weights": weights_norm}


class TorchvisionDeformableAlignment(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        dilation: int | tuple[int, int] = 1,
        groups: int = 1,
        deform_groups: int = 1,
        bias: bool | str = True,
        max_residue_magnitude: int = 10,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = _pair(kernel_size)
        self.stride = _pair(stride)
        self.padding = _pair(padding)
        self.dilation = _pair(dilation)
        self.groups = int(groups)
        self.deform_groups = int(deform_groups)
        self.max_residue_magnitude = int(max_residue_magnitude)

        self.weight = nn.Parameter(
            torch.empty(self.out_channels, self.in_channels // self.groups, *self.kernel_size)
        )
        if bias in (True, "auto"):
            self.bias = nn.Parameter(torch.empty(self.out_channels))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

        self.conv_offset = nn.Sequential(
            nn.Conv2d(2 * self.out_channels + 2, self.out_channels, 3, 1, 1),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv2d(self.out_channels, self.out_channels, 3, 1, 1),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv2d(self.out_channels, self.out_channels, 3, 1, 1),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv2d(self.out_channels, 27 * self.deform_groups, 3, 1, 1),
        )
        self.init_offset()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=1)
        if self.bias is not None:
            nn.init.constant_(self.bias, 0)

    def init_offset(self) -> None:
        nn.init.constant_(self.conv_offset[-1].weight, 0)
        nn.init.constant_(self.conv_offset[-1].bias, 0)

    def forward(self, x: torch.Tensor, ref: torch.Tensor, wrap_x: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        extra_feat = torch.cat([wrap_x, ref, flow], dim=1)
        out = self.conv_offset(extra_feat)
        o1, o2, mask = torch.chunk(out, 3, dim=1)
        offset = self.max_residue_magnitude * torch.tanh(torch.cat((o1, o2), dim=1))
        offset = offset + flow.flip(1).repeat(1, offset.size(1) // 2, 1, 1)
        mask = torch.sigmoid(mask)
        return deform_conv2d(
            x,
            offset,
            self.weight,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            mask,
        )


def flow_warp(
    x: torch.Tensor,
    flow: torch.Tensor,
    interpolation: str = "bilinear",
    padding_mode: str = "zeros",
    align_corners: bool = True,
) -> torch.Tensor:
    if x.size()[-2:] != flow.size()[1:3]:
        raise ValueError(f"The spatial sizes of input ({x.size()[-2:]}) and flow ({flow.size()[1:3]}) are not the same.")
    _, _, h, w = x.size()
    grid_y, grid_x = torch.meshgrid(torch.arange(0, h, device=x.device), torch.arange(0, w, device=x.device), indexing="ij")
    grid = torch.stack((grid_x, grid_y), 2).type_as(x)
    grid_flow = grid + flow
    grid_flow_x = 2.0 * grid_flow[:, :, :, 0] / max(w - 1, 1) - 1.0
    grid_flow_y = 2.0 * grid_flow[:, :, :, 1] / max(h - 1, 1) - 1.0
    grid_flow = torch.stack((grid_flow_x, grid_flow_y), dim=3)
    return F.grid_sample(x, grid_flow, mode=interpolation, padding_mode=padding_mode, align_corners=align_corners)


class SBFBurstRGBx2(nn.Module):
    def __init__(
        self,
        num_frames: int = 9,
        in_channels: int = 3,
        mid_channels: int = 64,
        encoder_blocks: int = 40,
        ref_index: int = 0,
        clamp_output: bool = False,
        sr_hr_refine: bool = False,
        flow_backend: str = "pwc",
        flow_path: Optional[str | Path] = None,
        flow_freeze: bool = True,
        weights_path: Optional[str | Path] = None,
        strict_load: bool = True,
    ) -> None:
        super().__init__()
        if flow_backend != "pwc":
            raise ValueError("Docker SBFBurst runtime only supports flow_backend='pwc'.")
        if in_channels != 3:
            raise ValueError(f"SBFBurstRGBx2 expects in_channels=3, got {in_channels}")
        if not 0 <= ref_index < num_frames:
            raise ValueError(f"ref_index={ref_index} is out of range for num_frames={num_frames}")
        self.num_frames = int(num_frames)
        self.in_channels = int(in_channels)
        self.mid_channels = int(mid_channels)
        self.encoder_blocks = int(encoder_blocks)
        self.ref_index = int(ref_index)
        self.clamp_output = bool(clamp_output)
        self.sr_hr_refine = bool(sr_hr_refine)
        self.flow_backend = "pwc"
        self.flow_freeze = bool(flow_freeze)
        self.strict_load = bool(strict_load)
        self.weights_path = _resolve_optional_path(weights_path)
        self.flow_path = _resolve_optional_path(flow_path)

        self.pwcnet = PWCNet(
            load_pretrained=self.flow_path is not None,
            weights_path=str(self.flow_path) if self.flow_path is not None else None,
            rgb2bgr=False,
        )
        if self.flow_freeze:
            for parameter in self.pwcnet.parameters():
                parameter.requires_grad = False

        self.deformable_alignment = TorchvisionDeformableAlignment(
            self.mid_channels,
            self.mid_channels,
            3,
            padding=1,
            deform_groups=8,
            max_residue_magnitude=10,
        )
        self.preencoder = ResidualBlocksWithInputConv(self.in_channels, self.mid_channels, 5)
        self.encoder = ResidualBlocksWithInputConv(2 * self.mid_channels, self.mid_channels, self.encoder_blocks)
        self.fusion = WeightedSum(
            self.mid_channels,
            offset_feat_dim=64,
            num_offset_feat_extractor_res=1,
            num_weight_predictor_res=3,
            offset_modulo=1.0,
            use_offset=True,
            ref_offset_noise=0.0,
            softmax=True,
            use_base_frame=True,
        )
        self.initial_conv_upsampling = ResidualBlocksWithInputConv(2 * self.mid_channels, self.mid_channels, 5)
        self.upsamplers = nn.Sequential(PixelShufflePack(self.mid_channels, self.mid_channels, 2, upsample_kernel=3))
        self.skippers_up = nn.Sequential(PixelShufflePack(self.in_channels, self.mid_channels, 2, upsample_kernel=3))
        self.leaky_relu = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        self.final_conv_block = nn.Sequential(
            nn.Conv2d(self.mid_channels, self.mid_channels, 3, 1, 1),
            self.leaky_relu,
            nn.Conv2d(self.mid_channels, self.in_channels, 3, 1, 1),
        )

        if self.weights_path is not None:
            self.load_weights(self.weights_path, strict=self.strict_load)

    def load_weights(self, path: str | Path, strict: Optional[bool] = None) -> None:
        resolved_path = _resolve_optional_path(path)
        if resolved_path is None:
            return
        state = torch.load(resolved_path, map_location="cpu", weights_only=False)
        self.load_state_dict(_extract_state_dict(state), strict=self.strict_load if strict is None else bool(strict))

    def _normalize_lrs(self, lrs: torch.Tensor) -> tuple[torch.Tensor, bool]:
        squeeze_batch = False
        if lrs.ndim == 4:
            lrs = lrs.unsqueeze(0)
            squeeze_batch = True
        if lrs.ndim != 5:
            raise ValueError(f"Expected 4D/5D lrs input, got shape {tuple(lrs.shape)}")
        if lrs.shape[1] == self.in_channels and lrs.shape[2] == self.num_frames:
            lrs = lrs.permute(0, 2, 1, 3, 4).contiguous()
        elif lrs.shape[1] == self.num_frames and lrs.shape[2] == self.in_channels:
            lrs = lrs.contiguous()
        else:
            raise ValueError(
                f"Unrecognized lrs layout. Got shape {tuple(lrs.shape)}; expected "
                f"(B,T,C,H,W) with T={self.num_frames},C={self.in_channels} or (B,C,T,H,W)."
            )
        if self.ref_index != 0:
            frame_order = [self.ref_index] + [idx for idx in range(self.num_frames) if idx != self.ref_index]
            lrs = lrs[:, frame_order].contiguous()
        return lrs, squeeze_batch

    @staticmethod
    def _normalize_for_pwc(images: torch.Tensor) -> torch.Tensor:
        burst = images.float()
        if burst.numel() == 0:
            return burst
        if float(burst.max().detach().cpu().item()) > 1.0:
            burst = burst / 255.0
        return burst.clamp(0.0, 1.0)

    def compute_flow(self, input_burst: torch.Tensor) -> torch.Tensor:
        batch_size, num_images, num_channels, height, width = input_burst.size()
        other_images = input_burst[:, 1:].reshape(-1, num_channels, height, width)
        ref_images = input_burst[:, :1].repeat(1, num_images - 1, 1, 1, 1).reshape(-1, num_channels, height, width)
        if not other_images.is_cuda:
            raise RuntimeError("PWCNet correlation backend requires CUDA tensors.")
        return self.pwcnet(self._normalize_for_pwc(other_images), self._normalize_for_pwc(ref_images))

    def compute_encoder_and_fusion(self, features: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        reference_features = features[:, :1].repeat(1, features.shape[1], 1, 1, 1)
        features = torch.cat((reference_features, features), dim=2)

        batch_size, num_bursts, num_features, height, width = features.size()
        encoded_features = self.encoder(features.view(-1, num_features, height, width))
        encoded_features = encoded_features.view(batch_size, num_bursts, self.mid_channels, height, width)

        reference_features = encoded_features[:, :1].repeat(1, num_bursts - 1, 1, 1, 1)
        other_features = encoded_features[:, 1:].contiguous()
        offsets = offsets.view(batch_size, num_bursts - 1, 2, height, width)
        return self.fusion({"ref_feat": reference_features, "oth_feat": other_features, "offsets": offsets})["fused_enc"]

    def decode_hr_latent(
        self,
        fused_encoder_feats: torch.Tensor,
        input_burst: torch.Tensor,
        base_feature: torch.Tensor,
    ) -> torch.Tensor:
        image_levels = [input_burst[:, 0]]
        for idx in range(len(self.skippers_up)):
            image_levels.append(self.skippers_up[idx](image_levels[idx]))

        fused_encoder_feats = torch.cat([base_feature, fused_encoder_feats], dim=1)
        fused_encoder_feats = self.initial_conv_upsampling(fused_encoder_feats)

        for idx in range(len(self.upsamplers)):
            fused_encoder_feats = self.leaky_relu(self.upsamplers[idx](fused_encoder_feats)) + image_levels[idx + 1]
        return fused_encoder_feats

    def finalize_sr(self, hr_latent: torch.Tensor) -> torch.Tensor:
        return self.final_conv_block(hr_latent)

    def forward(self, lrs: torch.Tensor, hr: torch.Tensor | None = None) -> torch.Tensor:
        if self.sr_hr_refine:
            raise RuntimeError("Docker SBFBurst runtime does not implement sr_hr_refine.")
        input_burst, squeeze_batch = self._normalize_lrs(lrs)
        batch_size, num_images, num_channels, height, width = input_burst.size()

        features = self.preencoder(input_burst.view(-1, num_channels, height, width))
        features = features.view(batch_size, num_images, -1, height, width)

        reference_features = features[:, :1].repeat(1, num_images - 1, 1, 1, 1).view(-1, *features.shape[-3:])
        other_features = features[:, 1:].contiguous().view(-1, *features.shape[-3:])

        optical_flows = self.compute_flow(input_burst).view(-1, 2, *features.shape[-2:])
        warped_other_features = flow_warp(
            other_features,
            optical_flows.permute(0, 2, 3, 1),
            padding_mode="border",
        )
        aligned_other_features = self.deformable_alignment(
            other_features,
            reference_features,
            warped_other_features,
            optical_flows,
        )
        aligned_other_features = aligned_other_features.view(batch_size, num_images - 1, -1, height, width)

        reference_features = reference_features.view(batch_size, num_images - 1, -1, height, width)[:, :1]
        encoder_input = torch.cat((reference_features, aligned_other_features), dim=1)
        fused_encoder_out = self.compute_encoder_and_fusion(encoder_input, optical_flows)
        reference_features = reference_features.view(batch_size, -1, height, width)

        sr = self.finalize_sr(self.decode_hr_latent(fused_encoder_out, input_burst, reference_features))
        if self.clamp_output:
            sr = sr.clamp(0.0, 1.0)
        if squeeze_batch:
            sr = sr.squeeze(0)
        return sr
