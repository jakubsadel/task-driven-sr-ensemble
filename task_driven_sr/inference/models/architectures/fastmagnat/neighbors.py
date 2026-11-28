"""Exact radius queries for a displaced, frame-major pixel grid.

The measured displacement bounds the search window; large displacements use
PyG instead. Edges retain PyG's target-major, source-major order, including
strict radius boundaries. Geometry remains differentiable in the caller.
"""
from functools import lru_cache
import math

import torch


_SOURCE = r'''
extern "C" __global__ void grid_radius_kernel(
    const float* pos, const float* targets, const long long* batches,
    long long* counts, const long long* offsets, long long* edges,
    int queries, int frames, int height, int width, int window,
    float radius_squared, long long total, int write) {
  int q = blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= queries) return;
  float y = targets[2*q], x = targets[2*q+1];
  int cy = (int)floorf(y), cx = (int)floorf(x);
  int y0 = max(0, cy-window), y1 = min(height-1, cy+window);
  int x0 = max(0, cx-window), x1 = min(width-1, cx+window);
  long long count = 0;
  for (int t = 0; t < frames; ++t)
    for (int iy = y0; iy <= y1; ++iy)
      for (int ix = x0; ix <= x1; ++ix) {
        long long node = ((batches[q]*frames+t)*height+iy)*width+ix;
        float dy = pos[2*node]-y, dx = pos[2*node+1]-x;
        // Match radius_cuda's dimension-ordered accumulation. Leaving this
        // as a+b lets NVRTC fuse the other product at a strict boundary.
        float dist = __fmul_rn(dy, dy);
        dist = __fmaf_rn(dx, dx, dist);
        if (dist < radius_squared) {
          if (write) {
            long long at = offsets[q] + count;
            edges[at] = node;
            edges[total+at] = q;
          }
          ++count;
        }
      }
  if (!write) counts[q] = count;
}
'''


@lru_cache(maxsize=None)
def _kernel(device):
    import cupy
    with cupy.cuda.Device(device):
        return cupy.RawKernel(_SOURCE, 'grid_radius_kernel')


class GridRadiusIndex:
    """An immutable index, shared by LR/HR queries and checkpoint recomputation."""

    @torch.no_grad()
    def __init__(self, positions):
        self.batch, self.frames, self.height, self.width, _ = positions.shape
        self.pos = positions.detach().reshape(-1, 2).contiguous()
        yy, xx = torch.meshgrid(
            torch.arange(self.height, device=positions.device, dtype=positions.dtype),
            torch.arange(self.width, device=positions.device, dtype=positions.dtype), indexing='ij')
        displacement = (positions.detach() - torch.stack((yy, xx), -1)).abs().amax().item()
        if not math.isfinite(displacement):
            raise ValueError('MagNAt positions must be finite')
        self.displacement = displacement

    @torch.no_grad()
    def query(self, targets, target_batch, r, max_num_neighbors):
        if not math.isfinite(r) or r <= 0:
            raise ValueError('Graph radius must be finite and positive')
        if len(targets) == 0:
            return torch.empty((2, 0), device=targets.device, dtype=torch.long)
        # The extra cell covers floor/rounding at pixel and radius boundaries.
        window = math.ceil(self.displacement + r) + 1
        if window > 8 or self.pos.dtype != torch.float32 or not self.pos.is_cuda:
            from torch_geometric.nn import radius
            source_batch = torch.arange(self.batch, device=self.pos.device).repeat_interleave(
                self.frames*self.height*self.width)
            edges = radius(self.pos, targets, r, source_batch, target_batch,
                           max_num_neighbors=max_num_neighbors, batch_size=self.batch).flip(0)
            counts = torch.bincount(edges[1], minlength=len(targets))
            if (counts >= max_num_neighbors).any():
                raise RuntimeError('MagNAt neighbour cap reached; increase the cap')
            return edges

        import cupy
        import numpy as np
        targets = targets.detach().contiguous()
        target_batch = target_batch.contiguous()
        counts = torch.empty(len(targets), device=targets.device, dtype=torch.long)
        device = targets.device.index
        with cupy.cuda.Device(device):
            stream = cupy.cuda.ExternalStream(torch.cuda.current_stream(device).cuda_stream, device_id=device)
            kernel = _kernel(device)
            prefix = (self.pos.data_ptr(), targets.data_ptr(), target_batch.data_ptr(), counts.data_ptr())
            dimensions = tuple(np.int32(v) for v in
                               (len(targets), self.frames, self.height, self.width, window))
            launch = ((len(targets)+127)//128,), (128,)
            kernel(*launch, (*prefix, 0, 0, *dimensions, np.float32(r*r), np.int64(0), np.int32(0)),
                   stream=stream)
            if (counts >= max_num_neighbors).any():
                raise RuntimeError('MagNAt neighbour cap reached; increase the cap')
            ends = counts.cumsum(0)
            total = ends[-1].item()
            offsets = ends - counts
            edges = torch.empty((2, total), device=targets.device, dtype=torch.long)
            kernel(*launch, (*prefix, offsets.data_ptr(), edges.data_ptr(), *dimensions,
                             np.float32(r*r), np.int64(total), np.int32(1)), stream=stream)
        return edges
