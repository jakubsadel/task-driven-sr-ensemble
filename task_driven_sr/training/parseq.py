"""Minimal PARSeq inference module used by the differentiable OCR loss.

This is a namespaced adaptation of PARSeq by Darwin Bautista. The upstream
license and notice are included beside this module.
"""

from __future__ import annotations

import math
import re
from functools import partial
from pathlib import Path
from typing import Optional, Sequence

import torch
import torch.nn.functional as F
from timm.models import VisionTransformer
from timm.models._manipulate import named_apply
from timm.layers import PatchEmbed
from torch import Tensor, nn
from torch.nn.modules import transformer
from torch.nn.utils.rnn import pad_sequence


FULL_CHARSET = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"


class CharsetAdapter:
    def __init__(self, charset: str) -> None:
        self.lowercase_only = charset == charset.lower()
        self.uppercase_only = charset == charset.upper()
        self.unsupported = re.compile(f"[^{re.escape(charset)}]")

    def __call__(self, label: str) -> str:
        if self.lowercase_only:
            label = label.lower()
        elif self.uppercase_only:
            label = label.upper()
        return self.unsupported.sub("", label)


class Tokenizer:
    def __init__(self, charset: str) -> None:
        self._itos = ("[E]", *tuple(charset), "[B]", "[P]")
        self._stoi = {token: index for index, token in enumerate(self._itos)}
        self.eos_id = self._stoi["[E]"]
        self.bos_id = self._stoi["[B]"]
        self.pad_id = self._stoi["[P]"]

    def encode(self, labels: list[str], device: torch.device) -> Tensor:
        encoded = [
            torch.tensor(
                [self.bos_id, *(self._stoi[char] for char in label), self.eos_id],
                dtype=torch.long,
                device=device,
            )
            for label in labels
        ]
        return pad_sequence(encoded, batch_first=True, padding_value=self.pad_id)


def _init_weights(module: nn.Module, name: str = "", exclude: Sequence[str] = ()) -> None:
    if any(map(name.startswith, exclude)):
        return
    if isinstance(module, nn.Linear):
        nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.trunc_normal_(module.weight, std=0.02)
    elif isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


class TokenEmbedding(nn.Module):
    def __init__(self, size: int, dim: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(size, dim)
        self.dim = dim

    def forward(self, tokens: Tensor) -> Tensor:
        return math.sqrt(self.dim) * self.embedding(tokens)


class Encoder(VisionTransformer):
    def __init__(self, img_size, patch_size, embed_dim, depth, num_heads, mlp_ratio) -> None:
        super().__init__(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=3,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=True,
            num_classes=0,
            global_pool="",
            class_token=False,
            embed_layer=PatchEmbed,
        )

    def forward(self, image: Tensor) -> Tensor:
        return self.forward_features(image)


class DecoderLayer(nn.Module):
    def __init__(self, dim: int, heads: int, feedforward: int, dropout: float) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(dim, feedforward)
        self.linear2 = nn.Linear(feedforward, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_c = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def _stream(self, tgt, tgt_norm, tgt_kv, memory, mask, padding_mask):
        value = self.self_attn(tgt_norm, tgt_kv, tgt_kv, attn_mask=mask, key_padding_mask=padding_mask)[0]
        tgt = tgt + self.dropout1(value)
        value = self.cross_attn(self.norm1(tgt), memory, memory)[0]
        tgt = tgt + self.dropout2(value)
        value = self.linear2(self.dropout(F.gelu(self.linear1(self.norm2(tgt)))))
        return tgt + self.dropout3(value)

    def forward(self, query, content, memory, query_mask=None, content_mask=None, padding_mask=None, update=True):
        query = self._stream(query, self.norm_q(query), self.norm_c(content), memory, query_mask, padding_mask)
        if update:
            content_norm = self.norm_c(content)
            content = self._stream(content, content_norm, content_norm, memory, content_mask, padding_mask)
        return query, content


class Decoder(nn.Module):
    def __init__(self, layer: DecoderLayer, depth: int, dim: int) -> None:
        super().__init__()
        self.layers = transformer._get_clones(layer, depth)
        self.norm = nn.LayerNorm(dim)

    def forward(self, query, content, memory, query_mask=None, content_mask=None, padding_mask=None):
        for index, layer in enumerate(self.layers):
            query, content = layer(
                query, content, memory, query_mask, content_mask, padding_mask,
                update=index != len(self.layers) - 1,
            )
        return self.norm(query)


class PARSeq(nn.Module):
    """Bare PARSeq network, without Lightning or download helpers."""

    def __init__(
        self,
        num_tokens: int = 97,
        max_label_length: int = 25,
        img_size: Sequence[int] = (32, 128),
        patch_size: Sequence[int] = (4, 8),
        embed_dim: int = 384,
        enc_num_heads: int = 6,
        enc_mlp_ratio: int = 4,
        enc_depth: int = 12,
        dec_num_heads: int = 12,
        dec_mlp_ratio: int = 4,
        dec_depth: int = 1,
        decode_ar: bool = False,
        refine_iters: int = 0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.max_label_length = int(max_label_length)
        self.decode_ar = bool(decode_ar)
        self.refine_iters = int(refine_iters)
        self.encoder = Encoder(img_size, patch_size, embed_dim, enc_depth, enc_num_heads, enc_mlp_ratio)
        layer = DecoderLayer(embed_dim, dec_num_heads, embed_dim * dec_mlp_ratio, dropout)
        self.decoder = Decoder(layer, dec_depth, embed_dim)
        self.head = nn.Linear(embed_dim, num_tokens - 2)
        self.text_embed = TokenEmbedding(num_tokens, embed_dim)
        self.pos_queries = nn.Parameter(torch.empty(1, self.max_label_length + 1, embed_dim))
        self.dropout = nn.Dropout(dropout)
        named_apply(partial(_init_weights, exclude=("encoder",)), self)
        nn.init.trunc_normal_(self.pos_queries, std=0.02)

    @property
    def device(self) -> torch.device:
        return self.head.weight.device

    def decode(self, tgt, memory, tgt_mask=None, padding_mask=None, tgt_query=None, query_mask=None):
        batch, length = tgt.shape
        null_context = self.text_embed(tgt[:, :1])
        embedded = self.pos_queries[:, : length - 1] + self.text_embed(tgt[:, 1:])
        content = self.dropout(torch.cat([null_context, embedded], dim=1))
        if tgt_query is None:
            tgt_query = self.pos_queries[:, :length].expand(batch, -1, -1)
        return self.decoder(self.dropout(tgt_query), content, memory, query_mask, tgt_mask, padding_mask)

    def forward(self, tokenizer: Tokenizer, images: Tensor, max_length: Optional[int] = None) -> Tensor:
        max_length = self.max_label_length if max_length is None else min(max_length, self.max_label_length)
        steps = max_length + 1
        batch = images.shape[0]
        memory = self.encoder(images)
        queries = self.pos_queries[:, :steps].expand(batch, -1, -1)
        causal = torch.triu(torch.ones((steps, steps), dtype=torch.bool, device=self.device), 1)
        if self.decode_ar:
            inputs = torch.full((batch, steps), tokenizer.pad_id, dtype=torch.long, device=self.device)
            inputs[:, 0] = tokenizer.bos_id
            outputs = []
            for index in range(steps):
                end = index + 1
                decoded = self.decode(
                    inputs[:, :end], memory, causal[:end, :end],
                    tgt_query=queries[:, index:end], query_mask=causal[index:end, :end],
                )
                current = self.head(decoded)
                outputs.append(current)
                if end < steps:
                    inputs[:, end] = current[:, 0].argmax(-1)
            logits = torch.cat(outputs, 1)
        else:
            bos = torch.full((batch, 1), tokenizer.bos_id, dtype=torch.long, device=self.device)
            logits = self.head(self.decode(bos, memory, tgt_query=queries))
        return logits


class FrozenPARSeq(nn.Module):
    """Frozen, permanently-eval PARSeq with gradients retained for its input."""

    def __init__(self, weights_path: str, *, charset: str = FULL_CHARSET, **model_kwargs) -> None:
        super().__init__()
        self.tokenizer = Tokenizer(charset)
        self.charset_adapter = CharsetAdapter(charset)
        self.model = PARSeq(num_tokens=len(self.tokenizer._itos), **model_kwargs)
        state = torch.load(Path(weights_path).expanduser(), map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)
        for parameter in self.parameters():
            parameter.requires_grad = False
        self.eval()

    def train(self, mode: bool = True):
        super().train(False)
        return self

    def forward(self, image: Tensor) -> Tensor:
        return self.model(self.tokenizer, image)

    def plate_cross_entropy(self, sr: Tensor, labels: Sequence[str]) -> Tensor:
        """Causal character CE per plate, averaged over its GT characters and EOS."""
        if sr.ndim != 4 or sr.shape[1] != 3 or sr.shape[0] != len(labels):
            raise ValueError("Expected one transcription per BCHW RGB plate image")
        if not labels or any(not (s.isascii() and s.isalnum()) for s in labels):
            raise ValueError("Expected nonempty, clean ASCII alphanumeric plate labels")
        if max(map(len, labels)) > self.model.max_label_length:
            raise ValueError("Plate exceeds PARSeq's maximum label length")

        images = F.interpolate(sr.float().clamp(0, 1), (32, 128), mode="bicubic",
                               align_corners=False, antialias=True)
        memory = self.model.encoder(images.clamp(0, 1).mul(2).sub(1))
        tokens = self.tokenizer.encode(list(labels), torch.device("cpu")).to(sr.device)
        prefix, targets = tokens[:, :-1], tokens[:, 1:]
        steps = prefix.shape[1]
        causal = torch.ones((steps, steps), dtype=torch.bool, device=sr.device).triu(1)
        padding = (prefix == self.tokenizer.pad_id) | (prefix == self.tokenizer.eos_id)
        hidden = self.model.decode(prefix, memory, tgt_mask=causal, query_mask=causal, padding_mask=padding)
        logits = self.model.head(hidden).float().transpose(1, 2)
        ce = F.cross_entropy(logits, targets, ignore_index=self.tokenizer.pad_id, reduction="none")
        return ce.sum(1) / targets.ne(self.tokenizer.pad_id).sum(1)


__all__ = ["CharsetAdapter", "FrozenPARSeq", "FULL_CHARSET", "PARSeq", "Tokenizer"]
