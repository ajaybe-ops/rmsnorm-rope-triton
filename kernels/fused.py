"""Fused RMSNorm -> RoPE, forward and backward, with no materialised intermediate.

The separate pipeline is::

    n = x * rstd * w          # write [B,T,H,D]
    y = rotate(n, cos, sin)   # read [B,T,H,D], write [B,T,H,D]

so it moves ``4 * B*T*H*D`` bytes of intermediate traffic (fp16/bf16) that the fused
kernel never touches.  This kernel keeps the normalised values in registers, applies the
rotation, and writes only ``y``.  The saved tensor is just ``rstd`` (one fp32 per row),
not the normalised activation.

Backward is the composition of the two analytic backward passes:

    dn = R(theta)^T dy
    g  = mean(dn * w * x)
    dx = rstd * (dn*w - rstd^2 * x * g)
    dw = sum_rows dn * x * rstd

The ``dw`` reduction uses deterministic row-split partials, never atomics.
"""

from __future__ import annotations

import torch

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
from .rope import LAYOUTS, _prepare

if HAS_TRITON:
    import triton
    import triton.language as tl


if HAS_TRITON:

    @triton.jit
    def _fused_fwd_kernel(
        X, W, COS, SIN, INV_FREQ, POS, Y, RSTD,
        D,
        HALF: tl.constexpr,
        BLOCK_H: tl.constexpr,
        INTERLEAVED: tl.constexpr,
        ON_THE_FLY: tl.constexpr,
        F64: tl.constexpr,
        H,
        eps,
    ):
        ACC: tl.constexpr = tl.float64 if F64 else tl.float32
        row = tl.program_id(0)
        base = row.to(tl.int64) * D
        bt = row // H
        pos = tl.load(POS + bt)

        i = tl.arange(0, BLOCK_H)
        cmask = i < HALF

        if INTERLEAVED:
            cols = tl.arange(0, 2 * BLOCK_H)
            dmask = cols < D
            x = tl.load(X + base + cols, mask=dmask, other=0.0).to(ACC)
            w = tl.load(W + cols, mask=dmask, other=0.0).to(ACC)
            x0, x1 = tl.split(tl.reshape(x, (BLOCK_H, 2)))
            w0, w1 = tl.split(tl.reshape(w, (BLOCK_H, 2)))
        else:
            x0 = tl.load(X + base + i, mask=cmask, other=0.0).to(ACC)
            x1 = tl.load(X + base + HALF + i, mask=cmask, other=0.0).to(ACC)
            w0 = tl.load(W + i, mask=cmask, other=0.0).to(ACC)
            w1 = tl.load(W + HALF + i, mask=cmask, other=0.0).to(ACC)

        mean_sq = tl.sum(x0 * x0 + x1 * x1, axis=0) / (2 * HALF)
        rstd = 1.0 / tl.sqrt(mean_sq + eps)
        tl.store(RSTD + row, rstd)

        n0 = x0 * rstd * w0
        n1 = x1 * rstd * w1

        if ON_THE_FLY:
            freq = tl.load(INV_FREQ + i, mask=cmask, other=0.0).to(ACC)
            theta = pos.to(ACC) * freq
            c = tl.cos(theta)
            s = tl.sin(theta)
        else:
            toff = pos * HALF + i
            c = tl.load(COS + toff, mask=cmask, other=0.0).to(ACC)
            s = tl.load(SIN + toff, mask=cmask, other=0.0).to(ACC)

        y0 = n0 * c - n1 * s
        y1 = n0 * s + n1 * c

        if INTERLEAVED:
            y = tl.reshape(tl.join(y0, y1), (2 * BLOCK_H,))
            tl.store(Y + base + cols, y.to(Y.dtype.element_ty), mask=dmask)
        else:
            tl.store(Y + base + i, y0.to(Y.dtype.element_ty), mask=cmask)
            tl.store(Y + base + HALF + i, y1.to(Y.dtype.element_ty), mask=cmask)

    @triton.jit
    def _fused_bwd_dx_kernel(
        X, DY, W, COS, SIN, INV_FREQ, POS, RSTD, DX,
        D,
        HALF: tl.constexpr,
        BLOCK_H: tl.constexpr,
        INTERLEAVED: tl.constexpr,
        ON_THE_FLY: tl.constexpr,
        F64: tl.constexpr,
        H,
    ):
        ACC: tl.constexpr = tl.float64 if F64 else tl.float32
        row = tl.program_id(0)
        base = row.to(tl.int64) * D
        bt = row // H
        pos = tl.load(POS + bt)
        rstd = tl.load(RSTD + row).to(ACC)

        i = tl.arange(0, BLOCK_H)
        cmask = i < HALF

        if INTERLEAVED:
            cols = tl.arange(0, 2 * BLOCK_H)
            dmask = cols < D
            x = tl.load(X + base + cols, mask=dmask, other=0.0).to(ACC)
            dy = tl.load(DY + base + cols, mask=dmask, other=0.0).to(ACC)
            w = tl.load(W + cols, mask=dmask, other=0.0).to(ACC)
            x0, x1 = tl.split(tl.reshape(x, (BLOCK_H, 2)))
            dy0, dy1 = tl.split(tl.reshape(dy, (BLOCK_H, 2)))
            w0, w1 = tl.split(tl.reshape(w, (BLOCK_H, 2)))
        else:
            x0 = tl.load(X + base + i, mask=cmask, other=0.0).to(ACC)
            x1 = tl.load(X + base + HALF + i, mask=cmask, other=0.0).to(ACC)
            dy0 = tl.load(DY + base + i, mask=cmask, other=0.0).to(ACC)
            dy1 = tl.load(DY + base + HALF + i, mask=cmask, other=0.0).to(ACC)
            w0 = tl.load(W + i, mask=cmask, other=0.0).to(ACC)
            w1 = tl.load(W + HALF + i, mask=cmask, other=0.0).to(ACC)

        if ON_THE_FLY:
            freq = tl.load(INV_FREQ + i, mask=cmask, other=0.0).to(ACC)
            theta = pos.to(ACC) * freq
            c = tl.cos(theta)
            s = tl.sin(theta)
        else:
            toff = pos * HALF + i
            c = tl.load(COS + toff, mask=cmask, other=0.0).to(ACC)
            s = tl.load(SIN + toff, mask=cmask, other=0.0).to(ACC)

        dn0 = dy0 * c + dy1 * s
        dn1 = -dy0 * s + dy1 * c
        t0 = dn0 * w0
        t1 = dn1 * w1

        g = tl.sum(t0 * x0 + t1 * x1, axis=0) / (2 * HALF)
        dx0 = rstd * (t0 - rstd * rstd * x0 * g)
        dx1 = rstd * (t1 - rstd * rstd * x1 * g)

        if INTERLEAVED:
            dx = tl.reshape(tl.join(dx0, dx1), (2 * BLOCK_H,))
            tl.store(DX + base + cols, dx.to(DX.dtype.element_ty), mask=dmask)
        else:
            tl.store(DX + base + i, dx0.to(DX.dtype.element_ty), mask=cmask)
            tl.store(DX + base + HALF + i, dx1.to(DX.dtype.element_ty), mask=cmask)

    @triton.jit
    def _fused_bwd_dw_kernel(
        X, DY, COS, SIN, INV_FREQ, POS, RSTD, DW,
        D,
        HALF: tl.constexpr,
        BLOCK_H: tl.constexpr,
        INTERLEAVED: tl.constexpr,
        ON_THE_FLY: tl.constexpr,
        F64: tl.constexpr,
        H,
        M,
        ROWS_PER: tl.constexpr,
    ):
        ACC: tl.constexpr = tl.float64 if F64 else tl.float32
        tile = tl.program_id(0)
        split = tl.program_id(1)
        i = tile * BLOCK_H + tl.arange(0, BLOCK_H)
        cmask = i < HALF
        acc0 = tl.zeros([BLOCK_H], ACC)
        acc1 = tl.zeros([BLOCK_H], ACC)

        lo = split * ROWS_PER
        for k in range(0, ROWS_PER):
            row = lo + k
            active = row < M
            base = row.to(tl.int64) * D
            bt = row // H
            pos = tl.load(POS + bt, mask=active, other=0)
            rstd = tl.load(RSTD + row, mask=active, other=0.0).to(ACC)

            if INTERLEAVED:
                off0 = 2 * i
                off1 = 2 * i + 1
            else:
                off0 = i
                off1 = HALF + i
            lm = cmask & active
            x0 = tl.load(X + base + off0, mask=lm, other=0.0).to(ACC)
            x1 = tl.load(X + base + off1, mask=lm, other=0.0).to(ACC)
            dy0 = tl.load(DY + base + off0, mask=lm, other=0.0).to(ACC)
            dy1 = tl.load(DY + base + off1, mask=lm, other=0.0).to(ACC)

            if ON_THE_FLY:
                freq = tl.load(INV_FREQ + i, mask=cmask, other=0.0).to(ACC)
                theta = pos.to(ACC) * freq
                c = tl.cos(theta)
                s = tl.sin(theta)
            else:
                toff = pos * HALF + i
                c = tl.load(COS + toff, mask=lm, other=0.0).to(ACC)
                s = tl.load(SIN + toff, mask=lm, other=0.0).to(ACC)

            dn0 = dy0 * c + dy1 * s
            dn1 = -dy0 * s + dy1 * c
            acc0 += dn0 * x0 * rstd
            acc1 += dn1 * x1 * rstd

        if INTERLEAVED:
            tl.store(DW + split.to(tl.int64) * D + 2 * i, acc0, mask=cmask)
            tl.store(DW + split.to(tl.int64) * D + 2 * i + 1, acc1, mask=cmask)
        else:
            tl.store(DW + split.to(tl.int64) * D + i, acc0, mask=cmask)
            tl.store(DW + split.to(tl.int64) * D + HALF + i, acc1, mask=cmask)


# ---------------------------------------------------------------------------------------
# Launch helpers
# ---------------------------------------------------------------------------------------
def fused_forward_triton(
    x, w, cos, sin, inv_freq, pos, eps, layout, on_the_fly,
    *, block_h: int | None = None, warps: int | None = None,
):
    squeeze = x.ndim == 3
    if squeeze:
        x = x.unsqueeze(0)
    b, t, h, d = x.shape
    half = d // 2
    block_h = block_h or block_for(half)
    warps = warps or warps_for(2 * block_h)
    y = torch.empty_like(x)
    rstd = torch.empty((b, t, h), device=x.device, dtype=acc_dtype(x))
    rows = b * t * h
    if rows:
        _fused_fwd_kernel[(rows,)](
            x, w, cos, sin, inv_freq, pos, y, rstd,
            d, half, block_h, LAYOUTS[layout], on_the_fly, is_f64(x), h, eps,
            num_warps=warps, num_stages=1,
        )
    return (y.squeeze(0) if squeeze else y), rstd


def fused_backward_triton(
    dy, x, w, rstd, cos, sin, inv_freq, pos, layout, on_the_fly,
    *, block_h: int | None = None, warps: int | None = None,
):
    squeeze = dy.ndim == 3
    if squeeze:
        dy = dy.unsqueeze(0)
    b, t, h, d = dy.shape
    half = d // 2
    block_h = block_h or block_for(half)
    warps = warps or warps_for(2 * block_h)
    dx = torch.empty_like(dy)
    rows = b * t * h
    if rows == 0:
        return dx, torch.zeros_like(w)

    _fused_bwd_dx_kernel[(rows,)](
        x, dy, w, cos, sin, inv_freq, pos, rstd, dx,
        d, half, block_h, LAYOUTS[layout], on_the_fly, is_f64(dy), h,
        num_warps=warps, num_stages=1,
    )

    dw_block = min(1024, block_for(half))
    n_tiles = triton.cdiv(half, dw_block)
    rows_per = min(128, max(1, next_power_of_2(rows)))
    splits = triton.cdiv(rows, rows_per)
    partial = torch.zeros((splits, d), device=x.device, dtype=acc_dtype(x))
    _fused_bwd_dw_kernel[(n_tiles, splits)](
        x, dy, cos, sin, inv_freq, pos, rstd, partial,
        d, half, dw_block, LAYOUTS[layout], on_the_fly, is_f64(dy), h, rows, rows_per,
        num_warps=warps_for(dw_block), num_stages=1,
    )
    dw = partial.sum(dim=0).to(w.dtype)
    return (dx.squeeze(0) if squeeze else dx), dw


# ---------------------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------------------
class _FusedRMSNormRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, cos, sin, inv_freq, pos, eps, layout_code, on_the_fly):
        layout = "interleaved" if layout_code else "split_half"
        x = x.contiguous()
        w = w.contiguous()
        if triton_active():
            y, rstd = fused_forward_triton(
                x, w, cos, sin, inv_freq, pos, eps, layout, on_the_fly
            )
        else:
            n = reference.rmsnorm_torch(x, w, eps)
            y = reference.rope_ref(n, cos, sin, layout, positions=pos)
            xf = x.double() if is_f64(x) else x.float()
            rstd = torch.rsqrt(xf.pow(2).mean(dim=-1) + eps)
        ctx.save_for_backward(x, w, rstd, cos, sin, inv_freq, pos)
        ctx.eps = eps
        ctx.layout_code = layout_code
        ctx.on_the_fly = on_the_fly
        return y

    @staticmethod
    def backward(ctx, dy):
        x, w, rstd, cos, sin, inv_freq, pos = ctx.saved_tensors
        layout = "interleaved" if ctx.layout_code else "split_half"
        dy = dy.contiguous()
        if triton_active():
            dx, dw = fused_backward_triton(
                dy, x, w, rstd, cos, sin, inv_freq, pos, layout, ctx.on_the_fly
            )
        else:
            with torch.enable_grad():
                xd = x.detach().requires_grad_(True)
                wd = w.detach().requires_grad_(True)
                n = reference.rmsnorm_torch(xd, wd, ctx.eps)
                y = reference.rope_ref(n, cos, sin, layout, positions=pos)
                dx, dw = torch.autograd.grad(y, (xd, wd), dy)
        return dx, dw, None, None, None, None, None, None, None


def fused_rmsnorm_rope(
    x: torch.Tensor,
    w: torch.Tensor,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    *,
    eps: float = 1e-6,
    layout: str = "interleaved",
    positions: torch.Tensor | None = None,
    inv_freq: torch.Tensor | None = None,
    base: float = 10000.0,
    on_the_fly: bool = False,
) -> torch.Tensor:
    cfg = _prepare(x, cos, sin, inv_freq, positions, layout, on_the_fly, base)
    return _FusedRMSNormRoPE.apply(
        x, w, cfg["cos"], cfg["sin"], cfg["inv_freq"], cfg["pos"],
        eps, cfg["layout_code"], cfg["on_the_fly"],
    )


__all__ = ["fused_rmsnorm_rope", "fused_forward_triton", "fused_backward_triton"]
