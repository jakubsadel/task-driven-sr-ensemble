"""MagNAt v2 (flow-driven variant).

Version of MagNAt v2 for xlpsr-challenge where graph node positions are
expected to already reflect any inter-view alignment (e.g. via
``transforms.ShiftNodesByFlow`` applied before model forward). The internal
correlation-based LR->LR and SR->HR registration modules from the sr-forge
version have been removed.

The model simply:
- Reads node features and positions as given.
- Fuses views through the graph neural network.
- Produces an SR residual added to a bicubic-upsampled leading LR.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.nn import modules, ModuleList

import torch_geometric as tg
from torch_geometric.nn import radius_graph
from torch_geometric.utils import add_remaining_self_loops

from srforge.data import GraphEntry
from srforge.models import Model
from srforge.registry import register_class

from srforge.models.MISR.TRMISR import Encoder
from srforge.nn.graph.aggregation import masked_median
from srforge.nn.graph.convert import graph_to_image2d, graph_to_image2d_uneven
from srforge.nn.graph.convolution import SplineGat
from srforge.nn.graph.dropout import EdgeDropout
from srforge.nn.graph.embedding import EdgeAttentionEmbedding
from srforge.nn.graph.interpolation import ConvolutionalUpscaling
from srforge.nn.graph.transforms import cartesian


@register_class
class MagNAt_v2(Model):
    """MagNAt v2 without internal registration — positions are set externally.

    Args:
        in_channels: Number of input image channels.
        d: Base feature dimension for the GNN.
        s: Shrinking-layer dimension after the encoder.
        scale: Upscaling factor (HR / LR).
        processing_layers: Number of non-linear GNN mapping layers between
            shrinking and expanding.
        attention_heads: Heads in :class:`EdgeAttentionEmbedding`.
        radius: Radius for the LR-LR ``radius_graph`` (in LR-coordinate
            units, after positions have been set externally). 1.0 covers
            8-connected grid neighbours.
        edge_dropout: Edge-dropout probability for the LR graph (0 disables).
            Self-loops are always preserved.
        remove_masked: Drop LR nodes flagged ``lr_masks=False`` (e.g. zero-
            padded pixels in heterogeneous-canvas batches) before the GNN
            sees them. Required when batches mix UFPR / Ukrainian / ELP.
        hr_pos_k: kNN degree for the HR↔LR bipartite graph in
            :meth:`_upscale_variable_hr` (each HR query attends to its
            ``hr_pos_k`` nearest LR neighbours).
        hr_pos_edge_scale: Scaling applied to the HR↔LR edge attribute
            (``rel_pos / hr_pos_edge_scale``) before SplineConv. Higher =
            tighter spatial bandwidth at the upscaling step.
        hr_pos_radius: Reserved for radius-based HR↔LR graph variants
            (kNN is the active path).
    """

    def __init__(
        self,
        in_channels: int = 3,
        d: int = 56,
        s: int = 16,
        scale: int = 2,
        processing_layers: int = 4,
        attention_heads: int = 1,
        radius: float = 1.0,
        edge_dropout: float = 0.0,
        remove_masked: bool = False,
        hr_pos_k: int = 6,
        hr_pos_edge_scale: float = 3.0,
        hr_pos_radius: float = 3.0,
        **kwargs,
    ):
        super().__init__()

        self.radius = radius
        self.in_channels = in_channels
        self.remove_masked = remove_masked
        self.scale = scale
        self.hr_pos_k = int(hr_pos_k)
        self.hr_pos_edge_scale = float(hr_pos_edge_scale)
        self.hr_pos_radius = hr_pos_radius  # legacy fallback path only

        self.edge_dropout = EdgeDropout(dropout_prob=edge_dropout)
        interp_nn = tg.nn.Sequential(
            "x, edge_index, edge_attr",
            [
                (
                    EdgeDropout(dropout_prob=edge_dropout),
                    "edge_index, edge_attr -> edge_index, edge_attr",
                ),
                (
                    EdgeAttentionEmbedding(
                        d, d, heads=attention_heads, edge_dim=2, add_self_loops=False
                    ),
                    "x, edge_index, edge_attr -> edge_attention",
                ),
                (
                    SplineGat(d, d, dim=2, kernel_size=9, degree=2),
                    "x, edge_index, edge_attr, edge_attention -> x",
                ),
                (modules.PReLU(), "x -> x"),
            ],
        )
        self.inner_upconv = ConvolutionalUpscaling(scale, legacy_mode=False, nn=interp_nn)
        self.encode = Encoder(channel_size=d, in_channels=2 * in_channels)

        self.shrinking = tg.nn.Sequential(
            "x, edge_index, edge_attr",
            [
                (
                    EdgeAttentionEmbedding(d, d, heads=attention_heads, edge_dim=2),
                    "x, edge_index, edge_attr -> edge_attention",
                ),
                (
                    SplineGat(d, s, dim=2, kernel_size=6, degree=2),
                    "x, edge_index, edge_attr, edge_attention -> x",
                ),
                (modules.PReLU(), "x -> x"),
            ],
        )
        non_linear_mapping = []
        for _ in range(processing_layers):
            non_linear_mapping.append(
                tg.nn.Sequential(
                    "x, edge_index, edge_attr",
                    [
                        (
                            tg.nn.SplineConv(s, s, dim=2, kernel_size=6, degree=2),
                            "x, edge_index, edge_attr -> x",
                        ),
                        (modules.PReLU(), "x -> x"),
                    ],
                )
            )
        self.non_linear_mapping = tg.nn.Sequential(
            "x, edge_index, edge_attr",
            [(layer, "x, edge_index, edge_attr -> x") for layer in non_linear_mapping],
        )

        self.expanding = tg.nn.Sequential(
            "x, edge_index, edge_attr",
            [
                (
                    tg.nn.SplineConv(s, d, dim=2, kernel_size=6, degree=2),
                    "x, edge_index, edge_attr -> x",
                ),
                (modules.PReLU(), "x -> x"),
            ],
        )
        kernel_size = 3
        padding = kernel_size // 2
        self.conv1 = torch.nn.Sequential(
            torch.nn.Conv2d(d, out_channels=d, kernel_size=kernel_size, padding=padding),
            torch.nn.PReLU(),
        )
        self.convs = ModuleList(
            [
                torch.nn.Sequential(torch.nn.Conv2d(d, d, 3, padding=1), torch.nn.PReLU())
                for _ in range(4)
            ]
        )
        self.final = torch.nn.Conv2d(
            d, out_channels=in_channels, kernel_size=kernel_size, padding=padding
        )

    def _upscale_variable_hr(self, batch: GraphEntry, x: torch.Tensor) -> torch.Tensor:
        """Variable-length counterpart to ``forward_hr_pos``.

        Uses **kNN** (each HR node connects to its ``hr_pos_k`` nearest LR
        nodes) rather than the radius-ball connectivity of
        ``ConvolutionalUpscaling.forward_hr_pos``. kNN gives a uniform per-
        node neighbourhood size regardless of how far the HR node's flow-
        shifted position sits from LR nodes, which keeps the SplineConv
        kernel's effective footprint consistent across the batch.

        Args:
            batch: graph with ``hr_pos`` ``(total_N_hr, 2)`` and
                   ``hr_count`` ``(B,)``.
            x:     LR node features ``(total_N_lr, d)`` after the LR-side GNN.
        """
        hr_pos = batch.hr_pos
        hr_count = batch.hr_count.long().view(-1)
        k = self.hr_pos_k
        device = x.device

        # Per-HR-node graph index, length total_N_hr.
        hr_batch_idx = torch.arange(
            hr_count.shape[0], device=device
        ).repeat_interleave(hr_count)

        # For each HR node, find its k nearest LR nodes (asymmetric direction
        # matters — we want each target to have exactly k incoming edges).
        #
        # torch_geometric.nn.knn(x, y, k, batch_x, batch_y) returns an
        # edge tensor of shape (2, total_N_hr * k) with row 0 indexing y and
        # row 1 indexing x. Calling with x=LR, y=HR gives "for each HR, its
        # k nearest LR" — row 0 = HR, row 1 = LR. Swap to match PyG's
        # bipartite MessagePassing convention (source, target) = (LR, HR).
        knn_index = tg.nn.knn(
            batch.pos, hr_pos, k=k,
            batch_x=batch.batch, batch_y=hr_batch_idx,
        )
        assign_index = torch.stack([knn_index[1], knn_index[0]], dim=0)

        # Normalising ``max_value`` controls the domain of the spline kernel.
        # Fixed scale (independent of kNN distances) keeps the kernel
        # consistent across samples. kNN neighbor distances can occasionally
        # exceed this scale for flow-shifted HR nodes; clamp to [0, 1] after
        # cartesian's internal normalisation so SplineConv never extrapolates
        # outside its basis (source of NaN gradients we hit in training).
        edge_attr = cartesian(
            (batch.pos, hr_pos), assign_index, max_value=self.hr_pos_edge_scale
        )
        edge_attr = edge_attr.clamp(0.0, 1.0)

        empty_x = torch.zeros(hr_pos.shape[0], x.shape[1], device=device)
        return self.inner_upconv.nn((x, empty_x), assign_index, edge_attr)

    @staticmethod
    def _scatter_to_image(
        hr_features: torch.Tensor,
        hr_flat_idx: torch.Tensor,
        hr_count: torch.Tensor,
        batch_size: int,
        H_hr: int,
        W_hr: int,
    ) -> torch.Tensor:
        """Scatter variable-length HR features into a dense ``(B, C, H, W)``.

        Padded HR positions (omitted from the graph) are left as zeros.
        """
        C = hr_features.shape[1]
        device = hr_features.device
        hr_batch_idx = torch.arange(batch_size, device=device).repeat_interleave(hr_count)
        # Build a (B, H_hr*W_hr, C) zero tensor and advanced-index into it.
        image_flat = hr_features.new_zeros(batch_size, H_hr * W_hr, C)
        image_flat[hr_batch_idx, hr_flat_idx] = hr_features
        # (B, H_hr*W_hr, C) -> (B, C, H_hr, W_hr)
        return image_flat.permute(0, 2, 1).reshape(batch_size, C, H_hr, W_hr).contiguous()

    def _lr_encode_and_process(
        self,
        batch: GraphEntry,
        tensor_x: torch.Tensor,
        nonpadded_pixels: torch.Tensor,
    ) -> torch.Tensor:
        """LR-side pipeline: encoder → graph construction → GNN.

        Runs once per forward; the HR-side upscaling in
        ``_upscale_and_finalize`` can be re-run multiple times against the
        returned features (used by v3 for SR→HR refinement).
        """
        batch_id = batch.batch
        leading_lr = any(batch.leading) if "leading" in batch else False

        nonpadded_images = (
            nonpadded_pixels.sum(dim=(-1, -2, -4)).unsqueeze(-1).to(bool)
        )

        pos = batch.pos
        batch_size, features, N, height, width = tensor_x.shape

        if leading_lr:
            refs = tensor_x[:, :, 0:1, :, :]
        else:
            refs = masked_median(tensor_x, nonpadded_pixels, dim=2, keepdim=True)
        refs = refs.expand(-1, -1, tensor_x.shape[2], -1, -1)
        stacked_input = torch.cat([tensor_x, refs], 1)
        stacked_input = torch.movedim(stacked_input, 2, 1).contiguous()
        stacked_input = stacked_input.view(
            batch_size * N, 2 * self.in_channels, height, width
        )[nonpadded_images.view(-1)]

        x = self.encode(stacked_input)
        x = x.movedim(1, -1).contiguous().view(-1, x.shape[1])

        if self.remove_masked:
            x = x[batch.lr_masks[:, 0]]
            pos = pos[batch.lr_masks[:, 0]]
            batch.pos = pos
            batch_id = batch_id[batch.lr_masks[:, 0]]
            batch.batch = batch_id

        edge_index = radius_graph(
            pos, r=self.radius, batch=batch_id, loop=True, max_num_neighbors=500
        )
        edge_attr = cartesian(pos, edge_index, max_value=self.radius)
        # Force every node to carry a self-loop. ``radius_graph`` with
        # ``loop=True`` *intends* to add one per node, but its
        # ``max_num_neighbors=500`` cap can silently drop the self-edge
        # in dense local clusters (multiple PWC-warped K-frame copies
        # converging to nearly-identical positions). Downstream
        # ``EdgeAttentionEmbedding(add_self_loops=True)`` then re-adds N
        # self-loops internally, producing an off-by-N edge_index
        # mismatch with the OUTER edge_index that crashes ``SplineGat``
        # in ``message`` (`weighted` vs `edge_attention` size mismatch).
        # add_remaining_self_loops only adds the missing ones — does
        # nothing when all N self-loops already exist. Costs ~free.
        edge_index, edge_attr = add_remaining_self_loops(
            edge_index, edge_attr,
            fill_value=0.5,            # mid-range cartesian edge_attr
            num_nodes=pos.size(0),
        )
        edge_index, edge_attr = self.edge_dropout(edge_index, edge_attr)
        batch.edge_index = edge_index
        batch.edge_attr = edge_attr

        x = self.shrinking(x, edge_index, edge_attr)
        x_res = x
        x = self.non_linear_mapping(x, edge_index, edge_attr)
        x = x + x_res
        x = self.expanding(x, edge_index, edge_attr)
        return x

    def _upscale_and_finalize(
        self,
        batch: GraphEntry,
        x: torch.Tensor,
        tensor_x: torch.Tensor,
    ) -> torch.Tensor:
        """HR-side pipeline: bipartite upscaling → conv head → leading residual.

        Uses ``batch.hr_pos`` as given. v3 calls this twice (once with default
        positions, once with PWC-refined positions). ``batch.hr_pos`` must be
        updated by the caller between calls; nothing else on ``batch`` is
        mutated here.
        """
        num_graphs = batch.num_graphs
        # Upscaling: when the entry carries variable-length ``hr_pos`` + scatter
        # metadata (``hr_count``, ``hr_flat_idx``, ``hr_image_shape``) we
        # bypass sr-forge's ``forward_hr_pos`` and run the radius-graph +
        # SplineConv ourselves — because sr-forge's path assumes a fixed
        # per-graph N_hr. The scatter step reconstructs the dense
        # ``(B, d, H_HR, W_HR)`` image with zeros in padded positions.
        has_hr_pos = hasattr(batch, "hr_pos") and batch.hr_pos is not None
        # Prefer the explicit ``hr_image_shape`` stamped by AttachDefaultHrPos /
        # AttachHrPosFromFlow — it carries the *actual* per-sample HR dims, which
        # is required when the dataset uses per-sample adaptive scaling (the SR
        # output size differs per sample, so deriving H_hr from LR × self.scale
        # is wrong). Fall back to the LR × self.scale computation when the entry
        # doesn't carry hr_image_shape (older datasets).
        _his = getattr(batch, "hr_image_shape", None)
        if _his is not None:
            # PyG batches a (2,) tensor per sample → (B, 2) after collation. All
            # samples in a homogeneous batch share the same shape, so [0] picks
            # any of them. Also handle the unbatched (2,) case defensively.
            if _his.ndim == 2:
                H_hr = int(_his[0, 0].item())
                W_hr = int(_his[0, 1].item())
            else:
                H_hr = int(_his[0].item())
                W_hr = int(_his[1].item())
        else:
            H_hr = int(batch.nodes_org_shape[0][-2] * self.scale)
            W_hr = int(batch.nodes_org_shape[0][-1] * self.scale)
        if has_hr_pos and hasattr(batch, "hr_count"):
            hr_features = self._upscale_variable_hr(batch, x)
            x = self._scatter_to_image(
                hr_features,
                batch.hr_flat_idx.long(),
                batch.hr_count.long(),
                num_graphs,
                H_hr,
                W_hr,
            )
        elif has_hr_pos:
            # Fixed-length hr_pos on the entry (older path, no scatter metadata).
            data = self.inner_upconv.forward_hr_pos(batch, x, r=self.hr_pos_radius)
            x = graph_to_image2d(data.lrs, num_graphs, lr_shape=(H_hr, W_hr))
        else:
            data = self.inner_upconv(batch, x, pos_mean=False)
            x = graph_to_image2d(data.lrs, num_graphs, lr_shape=(H_hr, W_hr))

        x = self.conv1(x)
        x_res = x
        for conv in self.convs:
            x = conv(x)
        x = x + x_res
        residual = self.final(x)

        leading_lr_img = tensor_x[:, :, 0, :, :]
        leading_up = F.interpolate(
            leading_lr_img, size=residual.shape[-2:], mode="bicubic", align_corners=False
        )
        return leading_up + residual

    def _forward(self, batch: GraphEntry):
        tensor_x, nonpadded_pixels = graph_to_image2d_uneven(batch)
        x = self._lr_encode_and_process(batch, tensor_x, nonpadded_pixels)
        return self._upscale_and_finalize(batch, x, tensor_x)
