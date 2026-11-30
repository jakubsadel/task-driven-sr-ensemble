"""Differentiable CCT-S v1 OCR supervision from the published FastPlate ONNX weights."""
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from task_driven_sr.inference.ocr.fastplate_onnx import load_plate_config


def _keras_name(layer: str, index: int) -> str:
    """Names emitted by the Keras exporter for successive instances of a layer."""
    return f"{layer}_{index}_1" if index else f"{layer}_1"


def _linear(kernel: Tensor, bias: Tensor) -> nn.Linear:
    # Keras dense kernels use input-by-output layout, including flattened attention heads.
    layer = nn.Linear(*kernel.shape, device="meta")
    layer.weight = nn.Parameter(kernel.T.contiguous(), requires_grad=False)
    layer.bias = nn.Parameter(bias.flatten(), requires_grad=False)
    return layer


def _dense(weights, path):
    return _linear(weights[f"{path}/Cast/ReadVariableOp:0"], weights[f"{path}/BiasAdd/ReadVariableOp:0"])


def _conv(kernel, *, stride=1, padding=0, groups=1, bias=None):
    outputs, inputs, height, width = kernel.shape
    layer = nn.Conv2d(inputs * groups, outputs, (height, width), stride, padding,
                      groups=groups, bias=False, device="meta")
    layer.weight = nn.Parameter(kernel, requires_grad=False)
    if bias is not None:
        layer.bias = nn.Parameter(bias, requires_grad=False)
    return layer


class _DynamicTanh(nn.Module):
    def __init__(self, weights, path):
        super().__init__()
        self.register_buffer("alpha", weights[f"{path}/Mul/ReadVariableOp:0"])
        self.register_buffer("scale", weights[f"{path}/mul_1/ReadVariableOp:0"])
        self.register_buffer("bias", weights[f"{path}/add/ReadVariableOp:0"])

    def forward(self, x):
        return self.scale * torch.tanh(self.alpha * x) + self.bias


class _Attention(nn.Module):
    def __init__(self, weights, path, *, reducer=False):
        super().__init__()
        self.heads, self.head_dim = weights[f"{path}/key_1/add/ReadVariableOp:0"].shape
        for name in ("query", "key", "value", "attention_output"):
            prefix = f"{path}/{name}_1"
            # The ONNX token reducer uses transposed Gemm weights for these two projections.
            if reducer and name == "query":
                kernel = weights["const_fold_opt__418"].T
            elif reducer and name == "attention_output":
                kernel = weights["Reshape__309:0"].T
            else:
                suffix = "Reshape_1:0" if name == "attention_output" else "Reshape:0"
                kernel = weights[f"{prefix}/{suffix}"]
            setattr(self, name, _linear(kernel, weights[f"{prefix}/add/ReadVariableOp:0"]))

    def _split_heads(self, x):
        return x.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)

    def forward(self, queries, tokens):
        x = F.scaled_dot_product_attention(
            self._split_heads(self.query(queries)), self._split_heads(self.key(tokens)),
            self._split_heads(self.value(tokens)),
        )
        return self.attention_output(x.transpose(1, 2).flatten(2))


class _Block(nn.Module):
    def __init__(self, weights, index):
        super().__init__()
        path = f"transformer_block_{index + 1}_1"
        self.norm1 = _DynamicTanh(weights, f"{path}/{_keras_name('dy_t', index * 2)}")
        norm2 = "dy_t_1_2" if index == 0 else _keras_name("dy_t", 2 * index + 1)
        self.norm2 = _DynamicTanh(weights, f"{path}/{norm2}")
        self.attention = _Attention(weights, f"{path}/{_keras_name('multi_head_attention', index)}")
        mlp = f"{path}/{_keras_name('mlp', index)}"
        self.mlp = nn.Sequential(
            _dense(weights, f"{mlp}/dense_{2 * index + 1}_1"), nn.GELU(),
            _dense(weights, f"{mlp}/dense_{2 * index + 2}_1"), nn.GELU(),
        )

    def forward(self, x):
        norm = self.norm1(x)
        x = x + self.attention(norm, norm)
        return x + self.mlp(self.norm2(x))


class FastPlateLoss(nn.Module):
    """Frozen global Latin-alphabet teacher. Optimize all nine slots, including padding."""

    def __init__(self, checkpoints: Path):
        super().__init__()
        import onnx
        from onnx.numpy_helper import to_array

        folder = Path(checkpoints) / "fastplate/cct-s-v1-global-model"
        self.config = load_plate_config(folder / "cct_s_v1_global_plate_config.yaml")
        graph = onnx.load(folder / "cct_s_v1_global.onnx").graph
        weights = {item.name.removeprefix("CCT_OCR_1/"): torch.from_numpy(to_array(item).copy())
                   for item in graph.initializer}
        self.stem = nn.ModuleList(
            _conv(weights[f"conv_stem_1/{name}/convolution/ReadVariableOp:0"], padding=1)
            for name in ("conv2d_1", "conv2d_1_2", "conv2d_2_1", "conv2d_3_1")
        )
        blur = weights["const_fold_opt__134"]
        self.blur_pool = _conv(blur, stride=2, groups=blur.shape[0])
        # Fuse the linear patch extraction and projection into one strided convolution.
        projection = weights["mlp_1/dense_1/Cast/ReadVariableOp:0"]
        extractor = weights["patch_extractor_1/Reshape__6"]
        kernel = (projection.T @ extractor.flatten(1)).reshape(-1, *extractor.shape[1:])
        self.patch_embedding = _conv(kernel, stride=2, bias=weights["mlp_1/dense_1/BiasAdd/ReadVariableOp:0"])
        self.register_buffer("positions", weights["pos_emb_1/Slice:0"])
        self.blocks = nn.Sequential(*(_Block(weights, index) for index in range(6)))
        self.register_buffer("slot_queries", weights["token_reducer_1/Reshape_1:0"])
        self.reducer = _Attention(weights, "token_reducer_1/multi_head_attention_6_1", reducer=True)
        self.classifier = _dense(weights, "vocab_projection_1/dense_13_1")
        self.eval()

    def logits(self, sr: Tensor) -> Tensor:
        """Return pre-softmax slot scores from RGB images in [0, 1]."""
        if sr.ndim != 4 or sr.shape[1] != 3:
            raise ValueError("FastPlate requires a batch of CHW RGB images")
        # The v1 ONNX graph rescales uint8 by 1/255. SR already uses this scale.
        x = F.interpolate(sr.float().clamp(0, 1), size=(self.config.img_height, self.config.img_width),
                          mode="bilinear", align_corners=False)
        x = F.gelu(self.stem[0](x))
        # TensorFlow SAME pads the right and bottom for both the max and blur pools.
        x = F.max_pool2d(F.pad(x, (0, 1, 0, 1), value=float("-inf")), 2, stride=1)
        x = self.blur_pool(F.pad(x, (0, 1, 0, 1)))
        for conv in self.stem[1:]:
            x = F.gelu(conv(x))
        x = F.gelu(self.patch_embedding(x)).flatten(2).transpose(1, 2)
        tokens = self.blocks(x + self.positions)
        slots = self.reducer(self.slot_queries.expand(sr.shape[0], -1, -1), tokens)
        return self.classifier(slots)

    def forward(self, sr: Tensor, labels: list[str], brazilian: list[bool]) -> Tensor:
        # This global teacher supervises plates of either origin.
        if len(labels) != sr.shape[0] or len(brazilian) != sr.shape[0] or not labels:
            raise ValueError("Expected one plate label and origin per image")
        targets = []
        for label in labels:
            if not 0 < len(label) <= self.config.max_plate_slots or self.config.pad_char in label:
                raise ValueError(f"Invalid FastPlate label {label!r}")
            padded = label.ljust(self.config.max_plate_slots, self.config.pad_char)
            targets.append([self.config.alphabet.index(char) for char in padded])
        logits = self.logits(sr).float()
        loss = F.cross_entropy(logits.transpose(1, 2), torch.tensor(targets, device=sr.device), reduction="none")
        return loss.mean(dim=1).mean()
