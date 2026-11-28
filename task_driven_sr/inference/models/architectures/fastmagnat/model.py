"""FastMagNAt from misr-ocr, adapted for dense RGB plate bursts at scale 2."""
import torch
from srforge.models import Model

from .alignment import FrozenPWC, flow_to_positions
from .checkpoint import ActivationCheckpointMixin


class OCRFastMagNAt(ActivationCheckpointMixin, Model):
    def __init__(self, in_channels: int = 3, d=56, s=16, scale: int = 2, processing_layers: int = 4,
                 attention_heads: int = 1, radius: float = 1.0, filter_size: int = 9,
                 regnet_bias: bool = True, remove_masked=False,
                 edge_dropout: float = 0.3, registration="pwc", num_frames=9,
                 pwc_weights_path="assets/weights/pwcnet-network-default.pth",
                 upsample_chunk_size=32768, use_checkpoint=True, pwc_pair_batch_size=8,
                 max_num_neighbors=256, spline_weight_grad="cell", neighbor_search="grid",
                 attention_backend="folded", grouped_lr_layers=None):
        from torch.nn import modules, ModuleList
        import torch_geometric as tg
        from srforge.models.MISR.TRMISR import Encoder
        from srforge.nn.graph.embedding import EdgeAttentionEmbedding
        from srforge.nn.graph.convolution import SplineGat
        from srforge.nn.graph.interpolation import ConvolutionalUpscaling
        from srforge.nn.graph.dropout import EdgeDropout
        from .spline import CellSplineConv, CellSplineGat, GroupedSplineGat, GroupedSplineConv
        from .attention import FoldedEdgeAttention
        super().__init__()
        if registration not in ("pwc", "regnet"):
            raise ValueError("registration must be pwc or regnet")
        # native/grouped select the HR weight VJP only; cell replaces the
        # forward and all VJPs of every spline layer, HR and LR.
        if spline_weight_grad not in ("native", "grouped", "cell"):
            raise ValueError("spline_weight_grad must be native, grouped or cell")
        if spline_weight_grad == "cell" and grouped_lr_layers:
            raise ValueError("grouped_lr_layers does not apply to the cell backend")
        upsampling_spline = {"native": SplineGat, "grouped": GroupedSplineGat,
                             "cell": CellSplineGat}[spline_weight_grad]
        if attention_backend not in ("native", "folded"):
            raise ValueError("attention_backend must be native or folded")
        attention = FoldedEdgeAttention if attention_backend == "folded" else EdgeAttentionEmbedding
        if isinstance(grouped_lr_layers, str):
            raise ValueError("grouped_lr_layers must be a list of LR layer names")
        grouped_lr_layers = set(grouped_lr_layers or ())
        if grouped_lr_layers - {"shrinking", "mapping", "expanding"}:
            raise ValueError("grouped_lr_layers supports shrinking, mapping, expanding")
        shrinking_spline = GroupedSplineGat if "shrinking" in grouped_lr_layers else SplineGat
        mapping_spline = GroupedSplineConv if "mapping" in grouped_lr_layers else tg.nn.SplineConv
        expanding_spline = GroupedSplineConv if "expanding" in grouped_lr_layers else tg.nn.SplineConv
        if spline_weight_grad == "cell":
            shrinking_spline = CellSplineGat
            mapping_spline = expanding_spline = CellSplineConv
        if in_channels != 3 or scale not in (2, 4, 8) or num_frames < 2:
            raise ValueError("MagNAt requires RGB, scale 2/4/8 and at least two frames")
        if attention_heads != 1:
            raise ValueError("SRForge SplineGat supports one attention head")
        if upsample_chunk_size < 1:
            raise ValueError("upsample_chunk_size must be positive")
        if remove_masked:
            raise ValueError("OCR bursts have no padded/masked nodes")
        if neighbor_search not in ("native", "grid"):
            raise ValueError("neighbor_search must be native or grid")
        self.neighbor_search = neighbor_search
        self.registration, self.num_frames = registration, num_frames
        self.upsample_chunk_size = upsample_chunk_size
        self.use_checkpoint = use_checkpoint
        if max_num_neighbors < 1:
            raise ValueError("max_num_neighbors must be positive")
        self.max_num_neighbors = max_num_neighbors
        self.radius = radius
        self.in_channels = in_channels
        self.remove_masked = remove_masked
        self.dyn_filter_size = filter_size
        if registration == "regnet":
            self.regnet = torch.nn.Sequential(
                torch.nn.Conv3d(in_channels=in_channels, out_channels=128, kernel_size=(2, 3, 3), stride=(2, 1, 1),
                                padding=(0, 1, 1), padding_mode='reflect'),
                torch.nn.LeakyReLU(0.2),
                torch.nn.Conv3d(in_channels=128, out_channels=64, kernel_size=(1, 3, 3), stride=(1, 1, 1),
                                padding=(0, 1, 1), padding_mode='reflect'),
                torch.nn.LeakyReLU(0.2),
                torch.nn.Conv3d(in_channels=64, out_channels=64, kernel_size=(1, 3, 3), stride=(1, 1, 1),
                                padding=(0, 1, 1), padding_mode='reflect'),
                torch.nn.LeakyReLU(0.2),
                torch.nn.Conv3d(in_channels=64, out_channels=64, kernel_size=(1, 3, 3), stride=(1, 1, 1),
                                padding=(0, 1, 1), padding_mode='reflect'),
                torch.nn.LeakyReLU(0.2),
                torch.nn.Conv3d(in_channels=64, out_channels=self.dyn_filter_size**2, kernel_size=(1, 3, 3), stride=(1, 1, 1),
                                padding=(0, 1, 1), padding_mode='reflect'),
            )

            def regnet_init(m):
                if isinstance(m, torch.nn.Conv3d):
                    torch.nn.init.xavier_normal_(m.weight)
                    torch.nn.init.constant_(m.bias, 0)
            self.regnet.apply(regnet_init)

            self.shift_lin = torch.nn.Linear(self.dyn_filter_size**2, 2, bias=regnet_bias)
            self.shift_lin.weight.data.zero_()
            if regnet_bias:
                self.shift_lin.bias.data.fill_(0.0)

        else:
            self.pwc = FrozenPWC(pwc_weights_path, pair_batch_size=pwc_pair_batch_size)

        self.edge_dropout = EdgeDropout(dropout_prob=edge_dropout)
        interp_nn = tg.nn.Sequential('x, edge_index, edge_attr',[
            (EdgeDropout(dropout_prob=edge_dropout, mask_self_loops=True), 'edge_index, edge_attr -> edge_index, edge_attr'),
            (attention(d, d, heads=attention_heads, edge_dim=2, add_self_loops=False),
             'x, edge_index, edge_attr -> edge_attention'),
            (upsampling_spline(d, d, dim=2, kernel_size=9, degree=2),
             'x, edge_index, edge_attr, edge_attention -> x'),
            (modules.PReLU(), 'x -> x'),
             ])
        self.inner_upconv = ConvolutionalUpscaling(scale, legacy_mode=False, nn=interp_nn)
        self.scale = scale
        self.encode = Encoder(channel_size=d, in_channels=2*in_channels)

        self.shrinking = tg.nn.Sequential('x, edge_index, edge_attr', [
            (attention(d, d, heads=attention_heads, edge_dim=2, add_self_loops=False), 'x, edge_index, edge_attr -> edge_attention'),
            (shrinking_spline(d, s, dim=2, kernel_size=6, degree=2),
             'x, edge_index, edge_attr, edge_attention -> x'),
            (modules.PReLU(), 'x -> x'),
        ])
        non_linear_mapping = []
        for _ in range(processing_layers):
            non_linear_mapping.append(tg.nn.Sequential('x, edge_index, edge_attr', [
                (mapping_spline(s, s, dim=2, kernel_size=6, degree=2), 'x, edge_index, edge_attr -> x'),
                (modules.PReLU(), 'x -> x'),
            ]))
        self.non_linear_mapping = tg.nn.Sequential('x, edge_index, edge_attr', [
            (layer, 'x, edge_index, edge_attr -> x')
            for layer in non_linear_mapping])

        self.expanding = tg.nn.Sequential('x, edge_index, edge_attr', [
            (expanding_spline(s, d, dim=2, kernel_size=6, degree=2), 'x, edge_index, edge_attr -> x'),
            (modules.PReLU(), 'x -> x'),
            ])
        kernel_size = 3
        padding = kernel_size // 2
        self.conv1 = torch.nn.Sequential(
            torch.nn.Conv2d(d, out_channels=d, kernel_size=kernel_size, padding=padding),
            torch.nn.PReLU()
        )
        self.convs = ModuleList([torch.nn.Sequential(
            torch.nn.Conv2d(d, d, 3, padding=1),
            torch.nn.PReLU()) for _ in range(4)])
        self.final = torch.nn.Sequential(
            torch.nn.Conv2d(d, out_channels=in_channels, kernel_size=kernel_size, padding=padding),
            torch.nn.PReLU()
        )


    def _upsample_chunk(self, x, pos, targets, source_batch, target_batch, batch_size, grid_index):
        from torch_geometric.nn import radius
        from srforge.nn.graph.transforms import cartesian
        # Query by HR destination: every attention softmax sees its entire
        # neighbourhood, independently of the chosen chunk size.
        if grid_index is not None:
            edges = grid_index.query(targets, target_batch, 2**0.5, self.max_num_neighbors)
        else:
            edges = radius(pos, targets, r=2**0.5, batch_x=source_batch,
                           batch_y=target_batch, batch_size=batch_size,
                           max_num_neighbors=self.max_num_neighbors).flip(0)
            counts = torch.bincount(edges[1], minlength=len(targets))
            if (counts >= self.max_num_neighbors).any():
                raise RuntimeError('MagNAt HR neighbour cap reached; increase the cap')
        attrs = cartesian((pos, targets), edges, max_value=2**0.5)
        empty = x.new_zeros(len(targets), x.shape[1])
        return self.inner_upconv.nn((x, empty), edges, attrs)

    def _reconstruct(self, x):
        x = self.conv1(x)
        residual = x
        for conv in self.convs:
            x = conv(x)
        return self.final(x + residual)

    def _registration_offsets(self, burst):
        """Registration as (row, col) offsets of every LR node, B,T,H,W,2."""
        batch, frames, channels, height, width = burst.shape
        if self.registration == 'pwc':
            _, flow = self.pwc(burst, bidirectional=False)
            return flow[:, :, [1, 0]].permute(0, 1, 3, 4, 2)
        pairs = torch.stack((burst[:, :1].expand_as(burst), burst), dim=2)
        pairs = pairs.reshape(batch, 2*frames, channels, height, width)
        logits = self.regnet(pairs[:, 2:].transpose(1, 2)).mean((-2, -1))
        shifts = self.shift_lin(logits.softmax(1).transpose(1, 2))
        shifts = torch.cat((torch.zeros_like(shifts[:, :1]), shifts), 1)
        return shifts[:, :, None, None].expand(batch, frames, height, width, 2)

    def _forward(self, lrs):
        if lrs.ndim != 5 or tuple(lrs.shape[1:3]) != (self.num_frames, self.in_channels):
            raise ValueError(f"Expected B,T,C,H,W with T={self.num_frames} and C={self.in_channels}")
        if not lrs.is_cuda or lrs.dtype != torch.float32 or torch.is_autocast_enabled("cuda"):
            raise ValueError("FastMagNAt requires CUDA FP32")
        burst = lrs.contiguous()
        grid = flow_to_positions(burst.new_zeros(*burst.shape[:2], 2, *burst.shape[-2:]))
        return self._fuse(burst, grid + self._registration_offsets(burst))

    def _fuse(self, burst, positions):
        """Encode, fuse on the LR graph and upsample; positions are B,T,H,W,2 (row, col)."""
        from torch_geometric.nn import radius_graph
        from srforge.nn.graph.transforms import cartesian
        batch, frames, channels, height, width = burst.shape
        features = torch.cat((burst, burst[:, :1].expand_as(burst)), dim=2)
        features = self._checkpoint(self.encode, features.flatten(0, 1))
        features = features.permute(0, 2, 3, 1).reshape(batch, -1, features.shape[1])
        yy, xx = torch.meshgrid(
            torch.arange(height*self.scale, device=burst.device, dtype=burst.dtype),
            torch.arange(width*self.scale, device=burst.device, dtype=burst.dtype), indexing='ij')
        targets = (torch.stack((yy, xx), -1).reshape(-1, 2) + .5)/self.scale - .5
        # One sparse disjoint union: batch IDs prevent edges between samples.
        nodes_per_sample = frames * height * width
        graph_ids = torch.arange(batch, device=burst.device)
        source_batch = graph_ids.repeat_interleave(nodes_per_sample)
        pos = positions.reshape(-1, 2)
        x = features.flatten(0, 1)
        grid_index = None
        if self.neighbor_search == 'grid':
            from .neighbors import GridRadiusIndex
            grid_index = GridRadiusIndex(positions)
            edges = grid_index.query(pos, source_batch, self.radius, self.max_num_neighbors)
        else:
            edges = radius_graph(pos, r=self.radius, batch=source_batch, batch_size=batch, loop=True,
                                 max_num_neighbors=self.max_num_neighbors)
            if (torch.bincount(edges[1], minlength=len(pos)) >= self.max_num_neighbors).any():
                raise RuntimeError('MagNAt LR neighbour cap reached')
        attrs = cartesian(pos, edges, max_value=self.radius)
        edges, attrs = self.edge_dropout(edges, attrs)
        x = self._checkpoint(self.shrinking, x, edges, attrs)
        x = x + self._checkpoint(self.non_linear_mapping, x, edges, attrs)
        x = self._checkpoint(self.expanding, x, edges, attrs)
        chunks = []
        # Chunk size is per image. Every call processes the corresponding HR
        # region of all graphs; splitting destinations never splits a softmax.
        for target in targets.split(self.upsample_chunk_size):
            count = len(target)
            batched_targets = target.repeat(batch, 1)
            target_batch = graph_ids.repeat_interleave(count)
            chunk = self._checkpoint(self._upsample_chunk, x, pos, batched_targets,
                                     source_batch, target_batch, batch, grid_index)
            chunks.append(chunk.reshape(batch, count, -1))
        x = torch.cat(chunks, dim=1).transpose(1, 2)
        x = x.reshape(batch, -1, height*self.scale, width*self.scale).contiguous()
        return self._checkpoint(self._reconstruct, x)
