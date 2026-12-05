"""RMSNorm forward + backward in Triton, with a custom autograd Function.

Kernel shape
------------
One program per row (a row is the last dimension, ``D``).  The forward kernel makes a
single pass over the row for the sum of squares, stores ``rstd`` for backward, then makes
a second pass to normalise and scale.  When ``BLOCK >= D`` the row is held in registers
between the two passes; when ``D > BLOCK`` the second pass re-reads the row from L1/L2
(not HBM, because the row was just touched).

Backward is analytic, not autograd-over-the-composition:

    y_i = x_i * r * w_i,        r = (mean(x^2) + eps)^(-1/2)
    dx_i = r * (w_i * dy_i - r^2 * x_i * mean_j(w_j * dy_j * x_j))
    dw_j = sum_rows dy_j * x_j * r

``dw`` is split across row-blocks into a small partial matrix and reduced with a
deterministic torch sum.  No atomics are used anywhere, so repeated runs are bit-identical.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from . import reference
from ._utils import (
    HAS_TRITON,
    acc_dtype,
    block_for,
    is_f64,
    next_power_of_2,
    triton_active,
    warps_for,
)

if HAS_TRITON:
    import triton
    import triton.language as tl


if HAS_TRITON:

    @triton.jit
    def _rmsnorm_fwd_kernel(
        X, W, Y, RSTD,
        N: tl.constexpr,
        eps,
        F64: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        ACC: tl.constexpr = tl.float64 if F64 else tl.float32
        row = tl.program_id(0)
        base = row.to(tl.int64) * N
        cols = tl.arange(0, BLOCK)
        acc = tl.zeros([BLOCK], ACC)

        for off in range(0, N, BLOCK):
            idx = off + cols
            mask = idx < N
            x = tl.load(X + base + idx, mask=mask, other=0.0).to(ACC)
            acc += x * x

        mean_sq = tl.sum(acc, axis=0) / N
        rstd = 1.0 / tl.sqrt(mean_sq + eps)
        tl.store(RSTD + row, rstd)

        for off in range(0, N, BLOCK):
            idx = off + cols
            mask = idx < N
            x = tl.load(X + base + idx, mask=mask, other=0.0).to(ACC)
            w = tl.load(W + idx, mask=mask, other=0.0).to(ACC)
            y = x * rstd * w
            tl.store(Y + base + idx, y.to(Y.dtype.element_ty), mask=mask)

    @triton.jit
    def _rmsnorm_bwd_dx_kernel(
        X, DY, W, DX, RSTD,
        N: tl.constexpr,
        F64: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        ACC: tl.constexpr = tl.float64 if F64 else tl.float32
        row = tl.program_id(0)
        base = row.to(tl.int64) * N
        cols = tl.arange(0, BLOCK)
        rstd = tl.load(RSTD + row).to(ACC)
        acc = tl.zeros([BLOCK], ACC)

        for off in range(0, N, BLOCK):
            idx = off + cols
            mask = idx < N
            x = tl.load(X + base + idx, mask=mask, other=0.0).to(ACC)
            dy = tl.load(DY + base + idx, mask=mask, other=0.0).to(ACC)
            w = tl.load(W + idx, mask=mask, other=0.0).to(ACC)
            acc += (dy * w) * x

        g = tl.sum(acc, axis=0) / N

        for off in range(0, N, BLOCK):
            idx = off + cols
            mask = idx < N
            x = tl.load(X + base + idx, mask=mask, other=0.0).to(ACC)
            dy = tl.load(DY + base + idx, mask=mask, other=0.0).to(ACC)
            w = tl.load(W + idx, mask=mask, other=0.0).to(ACC)
            dx = rstd * (dy * w - rstd * rstd * x * g)
            tl.store(DX + base + idx, dx.to(DX.dtype.element_ty), mask=mask)

    @triton.jit
    def _rmsnorm_bwd_dw_kernel(
        X, DY, RSTD, DW,
        N: tl.constexpr,
        M,
        F64: tl.constexpr,
        ROWS_PER: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Column-tiled partial dW: program (tile, split) owns ROWS_PER rows."""
        ACC: tl.constexpr = tl.float64 if F64 else tl.float32
        tile = tl.program_id(0)
        split = tl.program_id(1)
        cols = tile * BLOCK + tl.arange(0, BLOCK)
        mask = cols < N
        acc = tl.zeros([BLOCK], ACC)

        lo = split * ROWS_PER
        for k in range(0, ROWS_PER):
            row = lo + k
            active = row < M
            r = tl.load(RSTD + row, mask=active, other=0.0).to(ACC)
            base = row.to(tl.int64) * N
            rm = mask & active
            x = tl.load(X + base + cols, mask=rm, other=0.0).to(ACC)
            dy = tl.load(DY + base + cols, mask=rm, other=0.0).to(ACC)
            acc += dy * x * r

        tl.store(DW + split.to(tl.int64) * N + cols, acc, mask=mask)


# ---------------------------------------------------------------------------------------
# Launch helpers (also used by benchmarks to override the heuristic)
# ---------------------------------------------------------------------------------------
def _rows(x: torch.Tensor) -> int:
    return x.numel() // x.shape[-1] if x.numel() else 0


def rmsnorm_forward_triton(
    x: torch.Tensor,
    w: torch.Tensor,
    eps: float = 1e-6,
    *,
    block: int | None = None,
    warps: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    d = x.shape[-1]
    block = block or block_for(d)
    warps = warps or warps_for(block)
    rows = _rows(x)
    y = torch.empty_like(x)
    rstd = torch.empty(x.shape[:-1], device=x.device, dtype=acc_dtype(x))
    if rows:
        _rmsnorm_fwd_kernel[(rows,)](
            x, w, y, rstd,
            N=d, eps=eps, F64=is_f64(x), BLOCK=block,
            num_warps=warps, num_stages=1,
        )
    return y, rstd


def rmsnorm_backward_triton(
    dy: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor,
    rstd: torch.Tensor,
    *,
    block: int | None = None,
    warps: int | None = None,
    dw_block: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    d = x.shape[-1]
    rows = _rows(x)
    dx = torch.empty_like(x)
    if rows == 0:
        return dx, torch.zeros_like(w)

    block = block or block_for(d)
    warps = warps or warps_for(block)
    _rmsnorm_bwd_dx_kernel[(rows,)](
        x, dy, w, dx, rstd,
        N=d, F64=is_f64(x), BLOCK=block,
        num_warps=warps, num_stages=1,
    )

    dw_block = dw_block or min(1024, block_for(d))
    n_tiles = triton.cdiv(d, dw_block)
    rows_per = min(128, max(1, next_power_of_2(rows)))
    splits = triton.cdiv(rows, rows_per)
    partial = torch.zeros((splits, d), device=x.device, dtype=acc_dtype(x))
    _rmsnorm_bwd_dw_kernel[(n_tiles, splits)](
        x, dy, rstd, partial,
        N=d, M=rows, F64=is_f64(x), ROWS_PER=rows_per, BLOCK=dw_block,
        num_warps=warps_for(dw_block), num_stages=1,
    )
    dw = partial.sum(dim=0).to(w.dtype)
    return dx, dw


# ---------------------------------------------------------------------------------------
# CPU fallback (no CUDA and no interpreter): same algebra, no Triton
# ---------------------------------------------------------------------------------------
def _fallback_forward(x, w, eps):
    xf = x.double() if is_f64(x) else x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1) + eps)
    y = (xf * rstd.unsqueeze(-1) * w.float()).to(x.dtype)
    return y, rstd


# ---------------------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------------------
class _RMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, eps: float):
        x = x.contiguous()
        w = w.contiguous()
        if triton_active():
            y, rstd = rmsnorm_forward_triton(x, w, eps)
        else:
            y, rstd = _fallback_forward(x, w, eps)
        ctx.save_for_backward(x, w, rstd)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, w, rstd = ctx.saved_tensors
        dy = dy.contiguous()
        if triton_active():
            dx, dw = rmsnorm_backward_triton(dy, x, w, rstd)
        else:
            dx, dw = reference.rmsnorm_torch_backward(dy, x, w, rstd)
        return dx, dw, None


def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """RMSNorm over the last dimension; supports (..., D) and arbitrary D."""
    return _RMSNormFunction.apply(x, w, eps)


__all__ = [
    "rmsnorm",
    "rmsnorm_forward_triton",
    "rmsnorm_backward_triton",
]
