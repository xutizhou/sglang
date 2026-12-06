"""Triton kernel for building Humming EP scatter-index masks in a single launch."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _build_scatter_idx_kernel(
        ids_ptr, out_ptr, num_experts, n_elems, BLOCK: tl.constexpr
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elems
        eid = tl.load(ids_ptr + offs, mask=mask, other=-1)
        valid = (eid >= 0) & (eid < num_experts)
        out = tl.where(valid, offs.to(tl.int32), -1)
        tl.store(out_ptr + offs, out, mask=mask)

    _TRITON_SCATTER_OK = True
except ImportError:
    _build_scatter_idx_kernel = None
    _TRITON_SCATTER_OK = False

_SCATTER_WARMED_DEVICES: set[int] = set()


def warmup_humming_scatter_idx(num_experts: int) -> None:
    """Eagerly JIT-compile the scatter-index kernel on the active CUDA device outside capture."""
    if (
        not _TRITON_SCATTER_OK
        or not torch.cuda.is_available()
        or torch.cuda.is_current_stream_capturing()
    ):
        return
    dev = torch.cuda.current_device()
    if dev not in _SCATTER_WARMED_DEVICES:
        dummy = torch.zeros((1,), device=f"cuda:{dev}", dtype=torch.int32)
        build_humming_scatter_idx(dummy, max(1, int(num_experts)))


def build_humming_scatter_idx(
    topk_ids: torch.Tensor, num_experts: int
) -> torch.Tensor:
    """Build [nelems, 1] int32 scatter indices mapping valid local-EP rows to themselves and others to -1."""
    flat_ids = topk_ids.reshape(-1)
    n_elems = flat_ids.numel()
    if (
        _TRITON_SCATTER_OK
        and flat_ids.is_cuda
        and flat_ids.is_contiguous()
        and n_elems > 0
        and (
            flat_ids.device.index in _SCATTER_WARMED_DEVICES
            or not torch.cuda.is_current_stream_capturing()
        )
    ):
        out = torch.empty((n_elems, 1), device=flat_ids.device, dtype=torch.int32)
        grid = ((n_elems + 1023) // 1024,)
        _build_scatter_idx_kernel[grid](
            flat_ids, out, num_experts, n_elems, BLOCK=1024
        )
        _SCATTER_WARMED_DEVICES.add(flat_ids.device.index)
        return out
    row_idx = torch.arange(n_elems, device=flat_ids.device, dtype=torch.int32)
    valid = (flat_ids >= 0) & (flat_ids < num_experts)
    return torch.where(valid, row_idx, -1).unsqueeze(1)
