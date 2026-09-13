"""MagNAt v5 — v4 plus hierarchical context propagation on the LR side.

Motivation
----------
v4's codebook decision is purely local: each HR query sees ~6 LR
neighbours via :class:`GaussianBipartiteUp`, then attends to 37
prototypes. There's no mechanism for one stroke region to influence
another, so per-pixel character classification (O vs C, I vs 1) is
fundamentally limited by the small receptive field.

v5 inserts a graph hierarchical-pooling step **between** the LR
backbone and the bipartite upsampling:

::

    LR features (post-backbone)
        | pool   (graclus or voxel-grid; selectable via pool_method)
    Coarsened supernodes  +  Fourier-encoded normalised positions
        | message-passing (GATConv on the coarsened graph)
    Coarsened supernodes (now char-context- AND position-aware)
        | unpool (broadcast supernode feature to original LR nodes via cluster id)
    Enriched LR features (concat[orig, context])
        | linear projection back to original dim
    LR features (now carrying plate-wide context)
        | gauss_up to HR — same as v4
    HR features
        | codebook — same as v4

Every other piece (LR encoder, online PWC, codebook, recogniser
wrapper) is unchanged from v4 — v5 is a single insertion point.

Pool method
~~~~~~~~~~~
* ``pool_method: "graclus"`` (default): graclus normalised-cuts
  clustering with **feature-weighted edges**. Edge weight =
  cosine-similarity of the two nodes' features (clamped to ≥ 0). So
  adjacent LR nodes that look like they're in the same stroke / region
  get clustered together. Cluster IDs are non-differentiable but the
  edge weights flow through ``x`` so the backbone learns to produce
  cluster-friendly features. Variable K per sample (topology-driven).

* ``pool_method: "grid"``: voxel-grid binning by normalised position.
  Truly O(N), no graph dependency, no learning. Variable K via
  cell-occupancy. Cleanest fallback if graclus turns out to be slow
  on a particular graph.

Both alternatives replace :class:`torch_geometric.nn.EdgePooling`
(too slow due to Python-loop greedy matching) and
:class:`torch_geometric.nn.ASAPooling` (memory-explodes on
image-derived graphs at this node count due to its dense
attention-cluster matrix).

Position awareness
~~~~~~~~~~~~~~~~~~
Supernode positions are pooled alongside features (centroid via
``scatter_mean``), normalised by per-sample LR canvas dims (so a
``32×72`` UFPR canvas and a ``36×96`` Ukrainian canvas use the same
``[0, 1]`` coordinate range), and Fourier-encoded NeRF-style. The
encoded positions are concatenated to the supernode feature before
the first coarse GAT layer.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
from torch import nn
import torch.nn.functional as F
import torch_geometric as tg
from torch_geometric.nn import GATConv
from torch_geometric.nn.pool.consecutive import consecutive_cluster
from torch_geometric.utils import scatter
from torch_cluster import graclus_cluster

from srforge.data import GraphEntry
from srforge.registry import register_class

from task_driven_sr.inference.models.architectures.magnat.models.magnat_v4 import MagNAt_v4


@register_class
class MagNAt_v5(MagNAt_v4):
    """MagNAt v4 with hierarchical pooling-based context on LR side.

    Args extend :class:`MagNAt_v4`:
        n_pool_layers: Number of stacked pool/coarsen layers. Each
            iteration roughly halves node count (graclus) or compresses
            to grid cells (grid). ``0`` disables the hierarchical branch
            (model behaves like v4).
        pool_method: ``"graclus"`` (default — feature-weighted graph
            clustering) or ``"grid"`` (spatial voxel-binning).
        coarse_conv_layers: Number of GAT layers run on the coarsest
            (most-pooled) graph.
        coarse_heads: Attention heads in the coarse GAT layers.
        coarse_knn_k: kNN degree for rebuilding edges among supernodes
            before the GAT (purely position-based).
        fourier_bands: Number of frequency bands for the supernode
            position encoding (NeRF-style log-spaced, ``2^k * π``). Each
            band contributes 4 channels (sin + cos × y + x dims). 0
            disables position injection.
        grid_cells_h, grid_cells_w: Grid resolution for ``pool_method:
            "grid"``. Cells are normalised by per-sample canvas, so a
            4×8 grid produces ~32 cells per UFPR / ELP canvas.
    """

    def __init__(
        self,
        *args,
        n_pool_layers: int = 2,
        pool_method: str = "graclus",
        coarse_conv_layers: int = 2,
        coarse_heads: int = 1,
        coarse_knn_k: int = 8,
        fourier_bands: int = 6,
        grid_cells_h: int = 4,
        grid_cells_w: int = 8,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        d = self._feat_dim

        if pool_method not in ("graclus", "grid"):
            raise ValueError(
                f"pool_method must be 'graclus' or 'grid', got {pool_method!r}"
            )
        self.n_pool_layers = max(0, int(n_pool_layers))
        self.pool_method = pool_method
        self.coarse_conv_layers = max(0, int(coarse_conv_layers))
        self.coarse_knn_k = max(1, int(coarse_knn_k))
        self.fourier_bands = max(0, int(fourier_bands))
        self.grid_cells_h = max(1, int(grid_cells_h))
        self.grid_cells_w = max(1, int(grid_cells_w))

        # Cache log-spaced frequencies as a buffer so device-moves work
        # cleanly. ``2^k * π`` matches the NeRF / ViT-positional-embedding
        # convention.
        if self.fourier_bands > 0:
            freqs = (2.0 ** torch.arange(self.fourier_bands)) * math.pi
            self.register_buffer("_fourier_freqs", freqs, persistent=False)
        pos_enc_dim = 4 * self.fourier_bands  # sin+cos × {y, x} × bands

        if self.n_pool_layers > 0 and self.coarse_conv_layers > 0:
            # First coarse conv consumes (feature + Fourier(position)); the
            # rest see only feature since position info is now baked in.
            self.coarse_convs = nn.ModuleList([
                GATConv(
                    d + pos_enc_dim if i == 0 else d,
                    d,
                    heads=coarse_heads,
                    concat=False,
                    add_self_loops=True,
                )
                for i in range(self.coarse_conv_layers)
            ])
            # Combine original LR features with broadcast supernode
            # context. Concat then project keeps both signals available
            # to the downstream gauss_up.
            self.context_proj = nn.Linear(d * 2, d)
        else:
            self.coarse_convs = nn.ModuleList()
            self.context_proj = None

    # ── helpers ─────────────────────────────────────────────────────────

    def _fourier_encode(self, pos_norm: torch.Tensor) -> torch.Tensor:
        """NeRF-style positional encoding.

        Args:
            pos_norm: ``(N, 2)`` positions in ``[0, 1]``.
        Returns:
            ``(N, 4 * fourier_bands)``: ``[sin(2^k π y), cos(2^k π y),
            sin(2^k π x), cos(2^k π x)]`` for each frequency band.
        """
        angles = pos_norm.unsqueeze(-1) * self._fourier_freqs        # (N, 2, L)
        return torch.cat([angles.sin(), angles.cos()], dim=-1).flatten(-2)  # (N, 4L)

    def _pool_step(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        batch_idx: torch.Tensor,
        edge_index: torch.Tensor,
        canvas_hw: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """One pool layer. Returns (x_super, pos_super, batch_super,
        edge_index_super, cluster_id_per_input_node).

        ``cluster_id_per_input_node`` is a contiguous mapping in
        ``[0, N_super)`` — used by unpool to broadcast supernode
        features back to original nodes via simple indexing.
        """
        if self.pool_method == "graclus":
            # Feature-weighted edge weights: cosine sim, clamped to ≥ 0
            # so graclus treats them as merge affinities. Adjacent nodes
            # whose features look "in the same stroke" get clustered.
            row, col = edge_index[0], edge_index[1]
            w = F.cosine_similarity(x[row], x[col], dim=-1).clamp(min=1e-6)
            cluster = graclus_cluster(row, col, weight=w, num_nodes=x.size(0))
        else:  # "grid"
            # Voxel-grid: normalise pos by per-sample canvas, bin into
            # (grid_cells_h, grid_cells_w) cells, offset by sample to
            # keep batches separate.
            norm_pos = pos / canvas_hw[batch_idx]                     # (N, 2) in [0, 1]
            cell_y = (norm_pos[:, 0] * self.grid_cells_h).clamp(0, self.grid_cells_h - 1).long()
            cell_x = (norm_pos[:, 1] * self.grid_cells_w).clamp(0, self.grid_cells_w - 1).long()
            cells_per_sample = self.grid_cells_h * self.grid_cells_w
            cluster = batch_idx * cells_per_sample + cell_y * self.grid_cells_w + cell_x

        cluster, _ = consecutive_cluster(cluster)
        n_super = int(cluster.max().item()) + 1

        x_super = scatter(x, cluster, dim=0, dim_size=n_super, reduce="mean")
        pos_super = scatter(pos, cluster, dim=0, dim_size=n_super, reduce="mean")
        batch_super = scatter(
            batch_idx, cluster, dim=0, dim_size=n_super, reduce="max"
        )

        # Rebuild supernode-to-supernode edges via spatial kNN. Cheap
        # because n_super << N. Batch-aware so no cross-sample edges.
        ei_super = tg.nn.knn_graph(
            pos_super, k=self.coarse_knn_k, batch=batch_super, loop=False,
        )

        return x_super, pos_super, batch_super, ei_super, cluster

    # ── overrides ───────────────────────────────────────────────────────

    def _lr_encode_and_process(
        self,
        batch: GraphEntry,
        tensor_x: torch.Tensor,
        nonpadded_pixels: torch.Tensor,
    ) -> torch.Tensor:
        """v4 backbone + hierarchical context propagation."""
        x = super()._lr_encode_and_process(batch, tensor_x, nonpadded_pixels)
        if self.n_pool_layers == 0:
            return x

        # batch.edge_index / batch.batch / batch.pos were set by the
        # parent call (post-mask filtering).
        edge_index = batch.edge_index
        batch_idx = batch.batch
        pos = batch.pos                                       # (N_lr, 2) (y, x)

        # Per-sample LR canvas dims for normalising supernode positions
        # to the same [0, 1] range across canvases of different sizes
        # (UFPR 32×72, Ukrainian 36×96, ELP 32×72). nodes_org_shape:
        # (B, 4) = (C, K, H_lr, W_lr) per sample.
        canvas_hw = batch.nodes_org_shape[:, [2, 3]].float()  # (B, 2) → (H_lr, W_lr)

        # Diagnostic-mode capture: when ``self._capture_pool_info`` is True
        # (set externally by a viz tool), record per-level cluster maps
        # and supernode positions for visualisation. Off by default.
        capture = bool(getattr(self, "_capture_pool_info", False))
        if capture:
            captured_clusters: list[torch.Tensor] = []
            captured_pos_levels: list[torch.Tensor] = [pos.detach().cpu().clone()]
            captured_batch_levels: list[torch.Tensor] = [batch_idx.detach().cpu().clone()]

        # ── Pool down ──
        cluster_levels: list[torch.Tensor] = []
        x_curr, pos_curr, b_curr, ei_curr = x, pos, batch_idx, edge_index
        for _ in range(self.n_pool_layers):
            x_curr, pos_curr, b_curr, ei_curr, cluster = self._pool_step(
                x_curr, pos_curr, b_curr, ei_curr, canvas_hw,
            )
            cluster_levels.append(cluster)
            if capture:
                captured_clusters.append(cluster.detach().cpu())
                captured_pos_levels.append(pos_curr.detach().cpu().clone())
                captured_batch_levels.append(b_curr.detach().cpu().clone())

        if capture:
            batch.pool_clusters = captured_clusters
            batch.pool_pos_levels = captured_pos_levels
            batch.pool_batch_levels = captured_batch_levels

        # ── Inject Fourier-encoded positions before first coarse conv ──
        if self.fourier_bands > 0 and self.coarse_conv_layers > 0:
            pos_norm = pos_curr / canvas_hw[b_curr]            # (N_super, 2) in [0, 1]
            pos_enc = self._fourier_encode(pos_norm)
            x_first = torch.cat([x_curr, pos_enc], dim=-1)
            x_curr = F.gelu(self.coarse_convs[0](x_first, ei_curr))
            for conv in self.coarse_convs[1:]:
                x_curr = F.gelu(conv(x_curr, ei_curr))
        else:
            for conv in self.coarse_convs:
                x_curr = F.gelu(conv(x_curr, ei_curr))

        # ── Unpool: chain cluster IDs to broadcast supernode features
        # back to original LR nodes. Each cluster_id_lvl maps level-k
        # nodes to level-(k+1) supernode index, so iterating in reverse
        # gives us a per-original-LR-node lookup into the coarsest
        # x_curr. ──
        x_back = x_curr
        for cluster in reversed(cluster_levels):
            x_back = x_back[cluster]

        # x_back is now (N_lr_total, d) — same layout as the original x.
        return self.context_proj(torch.cat([x, x_back], dim=-1))
