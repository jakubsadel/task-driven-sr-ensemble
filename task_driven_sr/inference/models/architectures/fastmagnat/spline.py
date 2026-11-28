"""Spline weighting backends for MagNAt with unchanged weights and layout.

grouped: torch_spline_conv's original CUDA forward; only its atomic
weight-gradient reduction is replaced by grouped GEMMs.
cell: forward and every first gradient as one GEMM per spline cell.
The existing weight layout and parameter names are preserved, including
for checkpoint loading.
"""
import torch
from torch.autograd.function import once_differentiable
from torch_spline_conv import spline_basis, spline_weighting
from srforge.nn.graph.convolution import SplineGat
from torch_geometric.nn import SplineConv


def _grouped_weight_grad(x, basis, indices, grad_out, weight):
    """dW[k] = sum_(e,b: index[e,b]=k) basis[e,b] x[e]^T grad[e]."""
    result = torch.zeros_like(weight)
    if x.shape[0] == 0:
        return result
    flat_indices = indices.reshape(-1)
    order = torch.argsort(flat_indices)
    # One small GPU->CPU transfer gives all ragged GEMM boundaries. Never
    # materialize [edges, basis functions, input channels, output channels].
    counts = torch.bincount(flat_indices, minlength=weight.shape[0]).cpu().tolist()
    flat_basis = basis.reshape(-1)
    support = basis.shape[1]
    offset = 0
    # Bound the two gathered feature matrices independently of batch/graph size.
    terms_per_chunk = 262144
    for k, count in enumerate(counts):
        end = offset + count
        for start in range(offset, end, terms_per_chunk):
            selected = order[start:min(start + terms_per_chunk, end)]
            edges = torch.div(selected, support, rounding_mode='floor')
            lhs = x.index_select(0, edges)
            lhs.mul_(flat_basis.index_select(0, selected).unsqueeze(1))
            rhs = grad_out.index_select(0, edges)
            result[k].addmm_(lhs.t(), rhs)
        offset = end
    return result


class _GroupedSplineWeighting(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, basis, indices):
        ctx.save_for_backward(x, weight, basis, indices)
        if x.shape[0] == 0:
            return x.new_empty((0, weight.shape[2]))
        return spline_weighting(x, weight, basis, indices)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        x, weight, basis, indices = ctx.saved_tensors
        if x.shape[0] == 0:
            return (torch.zeros_like(x) if ctx.needs_input_grad[0] else None,
                    torch.zeros_like(weight) if ctx.needs_input_grad[1] else None,
                    torch.zeros_like(basis) if ctx.needs_input_grad[2] else None, None)
        grad_x = grad_weight = grad_basis = None
        if ctx.needs_input_grad[0]:
            # The input VJP is the same spline contraction with transposed W.
            grad_x = spline_weighting(grad_out, weight.transpose(1, 2).contiguous(),
                                      basis, indices)
        if ctx.needs_input_grad[1]:
            with torch.profiler.record_function('magnat::spline_grouped_weight_grad'):
                grad_weight = _grouped_weight_grad(x, basis, indices, grad_out, weight)
        if ctx.needs_input_grad[2]:
            # PWC is frozen, so production PWC never needs this path. Preserve
            # coordinate gradients for the trainable RegNet control as well.
            # Detached W prevents the native atomic weight backward from running.
            with torch.enable_grad():
                differentiable_basis = basis.detach().requires_grad_()
                output = spline_weighting(x.detach(), weight.detach(),
                                          differentiable_basis, indices)
                grad_basis, = torch.autograd.grad(output, differentiable_basis, grad_out)
        return grad_x, grad_weight, grad_basis, None


def grouped_spline_weighting(x, weight, basis, indices):
    """Original spline output; equivalent first gradients with bounded workspace."""
    return _GroupedSplineWeighting.apply(x, weight, basis, indices)


# Rows per cell GEMM; bounds the [rows, support * in_channels] workspace.
_CELL_ROWS = 262144


def _cell_spans(cells):
    """Sort edges by spline cell; return the order and contiguous row spans."""
    order = torch.argsort(cells)
    # One small GPU->CPU transfer gives all ragged GEMM boundaries.
    counts = torch.bincount(cells).cpu().tolist()
    spans, offset = [], 0
    for count in counts:
        for start in range(offset, offset + count, _CELL_ROWS):
            spans.append((start, min(start + _CELL_ROWS, offset + count)))
        offset += count
    return order, spans


class _CellSplineWeighting(torch.autograd.Function):
    """out[e] = [basis[e] (x) x[e]] @ stack_b W[indices[e, b]].

    For a given spline cell (indices[:, 0]) the whole index row is fixed, so
    all edges of one cell share the same stacked weight matrix. Each cell is
    then a dense GEMM instead of a per-edge contraction.
    """

    @staticmethod
    def forward(ctx, x, weight, basis, indices):
        support, in_channels = basis.shape[1], x.shape[1]
        out = x.new_empty((x.shape[0], weight.shape[2]))
        if x.shape[0] == 0:
            ctx.save_for_backward(x, weight, basis, indices[:0], indices[:0, 0])
            ctx.spans = []
            return out
        order, spans = _cell_spans(indices[:, 0])
        x_sorted, basis_sorted = x[order], basis[order]
        starts = torch.tensor([start for start, _ in spans], device=order.device)
        cell_indices = indices[order[starts]]
        out_sorted = torch.empty_like(out)
        for (start, end), cell in zip(spans, cell_indices):
            lhs = (basis_sorted[start:end].unsqueeze(2) * x_sorted[start:end].unsqueeze(1))
            torch.mm(lhs.reshape(end - start, support * in_channels),
                     weight[cell].reshape(support * in_channels, -1), out=out_sorted[start:end])
        out[order] = out_sorted
        ctx.save_for_backward(x_sorted, weight, basis_sorted, cell_indices, order)
        ctx.spans = spans
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        x_sorted, weight, basis_sorted, cell_indices, order = ctx.saved_tensors
        need_x, need_weight, need_basis = ctx.needs_input_grad[:3]
        support, in_channels = basis_sorted.shape[1], x_sorted.shape[1]
        grad_x = torch.zeros_like(x_sorted) if need_x else None
        grad_weight = torch.zeros_like(weight) if need_weight else None
        grad_basis = torch.zeros_like(basis_sorted) if need_basis else None
        if not ctx.spans:
            return grad_x, grad_weight, grad_basis, None
        grad_sorted = grad_out[order]
        for (start, end), cell in zip(ctx.spans, cell_indices):
            stacked = weight[cell].reshape(support * in_channels, -1)
            grad = grad_sorted[start:end]
            if need_x or need_basis:
                per_basis = (grad @ stacked.t()).view(end - start, support, in_channels)
                if need_x:
                    torch.sum(per_basis * basis_sorted[start:end].unsqueeze(2), 1,
                              out=grad_x[start:end])
                if need_basis:
                    torch.sum(per_basis * x_sorted[start:end].unsqueeze(1), 2,
                              out=grad_basis[start:end])
            if need_weight:
                lhs = (basis_sorted[start:end].unsqueeze(2) * x_sorted[start:end].unsqueeze(1))
                grad_weight.index_add_(0, cell, (lhs.reshape(end - start, -1).t() @ grad)
                                       .view(support, in_channels, -1))
        if need_x:
            grad_x = torch.empty_like(grad_x).index_copy_(0, order, grad_x)
        if need_basis:
            grad_basis = torch.empty_like(grad_basis).index_copy_(0, order, grad_basis)
        return grad_x, grad_weight, grad_basis, None


def cell_spline_weighting(x, weight, basis, indices):
    """Spline weighting as one GEMM per spline cell; same first gradients."""
    return _CellSplineWeighting.apply(x, weight, basis, indices)


class GroupedSplineGat(SplineGat):
    """Keep SRForge attention/root/bias semantics; optimize only weighting VJP."""
    def message(self, x_j, edge_attr, edge_attention):
        basis, indices = spline_basis(edge_attr, self.kernel_size,
                                      self.is_open_spline, self.degree)
        return grouped_spline_weighting(x_j, self.weight, basis, indices) * edge_attention


class GroupedSplineConv(SplineConv):
    """Keep PyG's aggregation/root/bias; substitute only the weight backward."""
    def message(self, x_j, edge_attr):
        basis, indices = spline_basis(edge_attr, self.kernel_size,
                                      self.is_open_spline, self.degree)
        return grouped_spline_weighting(x_j, self.weight, basis, indices)


class CellSplineGat(SplineGat):
    """Keep SRForge attention/root/bias semantics; cell-GEMM weighting."""
    def message(self, x_j, edge_attr, edge_attention):
        basis, indices = spline_basis(edge_attr, self.kernel_size,
                                      self.is_open_spline, self.degree)
        return cell_spline_weighting(x_j, self.weight, basis, indices) * edge_attention


class CellSplineConv(SplineConv):
    """Keep PyG's aggregation/root/bias semantics; cell-GEMM weighting."""
    def message(self, x_j, edge_attr):
        basis, indices = spline_basis(edge_attr, self.kernel_size,
                                      self.is_open_spline, self.degree)
        return cell_spline_weighting(x_j, self.weight, basis, indices)
