"""SRForge edge attention without its E-by-hidden-channel projection buffer."""
from typing import Optional

from torch import Tensor
import torch.nn.functional as F
from torch_geometric.utils import softmax
from srforge.nn.graph.embedding import EdgeAttentionEmbedding


class FoldedEdgeAttention(EdgeAttentionEmbedding):
    """Reassociate two linear edge operations; keep every original parameter.

Node projections, softmax grouping, dropout and state_dict remain upstream.
In particular, zero HR destinations still participate in autograd: a zero
gradient must not turn into None and silently disable AdamW weight decay.
"""

    def edge_update(self, alpha_j: Tensor, alpha_i: Optional[Tensor],
                    edge_attr: Optional[Tensor], index: Tensor,
                    ptr: Optional[Tensor], size_i: Optional[int]) -> Tensor:
        alpha = alpha_j if alpha_i is None else alpha_j + alpha_i
        if edge_attr is not None and self.lin_edge is not None:
            if edge_attr.dim() == 1:
                edge_attr = edge_attr.view(-1, 1)
            weight = self.lin_edge.weight.reshape(self.heads, self.out_channels, -1)
            coefficients = (weight * self.att_edge.reshape(
                self.heads, self.out_channels, 1)).sum(dim=1)
            alpha = alpha + F.linear(edge_attr, coefficients)
        alpha = F.leaky_relu(alpha, self.negative_slope)
        alpha = softmax(alpha, index, ptr, size_i)
        return F.dropout(alpha, p=self.dropout, training=self.training)
