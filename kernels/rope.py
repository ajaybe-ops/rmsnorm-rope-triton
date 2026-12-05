"""RoPE forward + backward in Triton.

Layouts
-------
``interleaved`` (GPT-NeoX): pairs are ``x[2i], x[2i+1]``.
``split_half`` (Llama/HF):  pairs are ``x[i], x[i + D/2]``.

Both use the same frequencies ``theta_i = pos * base^(-2i/D)`` for ``i < D/2``.

Coalescing
----------
The interleaved kernel loads the *whole row contiguously* and uses
``tl.reshape(row, (D/2, 2))`` + ``tl.split`` to separate even/odd elements.  A naive
pair of strided loads would issue each 128-byte sector twice (the odd lane fills the
half the even lane did not use); the reshape keeps one 128-bit-vectorised stream.
The split-half kernel loads two contiguous halves, so it is coalesced by construction.

Cos/sin
-------
Tables are shape ``(L, D/2)``.  For convenience a HF-style duplicated table of shape
``(L, D)`` is also accepted and its first half is used.  ``on_the_fly=True`` computes
``cos(pos * inv_freq)`` inside the kernel, which removes the table read at the cost of
two SFU ops per pair.  The kernel selects between them with a ``constexpr``.
"""

from __future__ import annotations

import torch

from . import reference
from ._utils import (
    HAS_TRITON,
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
    def _rope_fwd_kernel(
        X, COS, SIN, INV_FREQ, POS, Y,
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

        i = tl.arange(0, BLOCK_H)
        cmask = i < HALF

        if INTERLEAVED:
            cols = tl.arange(0, 2 * BLOCK_H)
            dmask = cols < D
            x = tl.load(X + base + cols, mask=dmask, other=0.0).to(ACC)
            x0, x1 = tl.split(tl.reshape(x, (BLOCK_H, 2)))
        else:
            x0 = tl.load(X + base + i, mask=cmask, other=0.0).to(ACC)
            x1 = tl.load(X + base + HALF + i, mask=cmask, other=0.0).to(ACC)

        if ON_THE_FLY:
            freq = tl.load(INV_FREQ + i, mask=cmask, other=0.0).to(ACC)
            theta = pos.to(ACC) * freq
            c = tl.cos(theta)
            s = tl.sin(theta)
        else:
            toff = pos * HALF + i
            c = tl.load(COS + toff, mask=cmask, other=0.0).to(ACC)
            s = tl.load(SIN + toff, mask=cmask, other=0.0).to(ACC)

        y0 = x0 * c - x1 * s
        y1 = x0 * s + x1 * c

        if INTERLEAVED:
            y = tl.reshape(tl.join(y0, y1), (2 * BLOCK_H,))
            tl.store(Y + base + cols, y.to(Y.dtype.element_ty), mask=dmask)
        else:
            tl.store(Y + base + i, y0.to(Y.dtype.element_ty), mask=cmask)
            tl.store(Y + base + HALF + i, y1.to(Y.dtype.element_ty), mask=cmask)

    @triton.jit
    def _rope_bwd_kernel(
        DY, COS, SIN, INV_FREQ, POS, DX,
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

        i = tl.arange(0, BLOCK_H)
        cmask = i < HALF

        if INTERLEAVED:
            cols = tl.arange(0, 2 * BLOCK_H)
            dmask = cols < D
            dy = tl.load(DY + base + cols, mask=dmask, other=0.0).to(ACC)
            dy0, dy1 = tl.split(tl.reshape(dy, (BLOCK_H, 2)))
        else:
            dy0 = tl.load(DY + base + i, mask=cmask, other=0.0).to(ACC)
            dy1 = tl.load(DY + base + HALF + i, mask=cmask, other=0.0).to(ACC)

        if ON_THE_FLY:
            freq = tl.load(INV_FREQ + i, mask=cmask, other=0.0).to(ACC)
            theta = pos.to(ACC) * freq
            c = tl.cos(theta)
            s = tl.sin(theta)
        else:
            toff = pos * HALF + i
            c = tl.load(COS + toff, mask=cmask, other=0.0).to(ACC)
            s = tl.load(SIN + toff, mask=cmask, other=0.0).to(ACC)

        # transpose of the forward rotation
        dx0 = dy0 * c + dy1 * s
        dx1 = -dy0 * s + dy1 * c

        if INTERLEAVED:
            dx = tl.reshape(tl.join(dx0, dx1), (2 * BLOCK_H,))
            tl.store(DX + base + cols, dx.to(DX.dtype.element_ty), mask=dmask)
        else:
            tl.store(DX + base + i, dx0.to(DX.dtype.element_ty), mask=cmask)
            tl.store(DX + base + HALF + i, dx1.to(DX.dtype.element_ty), mask=cmask)


# ---------------------------------------------------------------------------------------
# Preparation
# ---------------------------------------------------------------------------------------
LAYOUTS = {"interleaved": 1, "split_half": 0}


def _table_dtype(x: torch.Tensor) -> torch.dtype:
    return torch.float64 if is_f64(x) else torch.float32


def _prepare(
    x: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    inv_freq: torch.Tensor | None,
    positions: torch.Tensor | None,
    layout: str,
    on_the_fly: bool,
    base: float,
) -> dict:
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {sorted(LAYOUTS)}, got {layout!r}")
    if x.ndim == 3:
        x = x.unsqueeze(0)
        squeeze = True
    elif x.ndim == 4:
        squeeze = False
    else:
        raise ValueError(f"expected (B,T,H,D) or (T,H,D), got {tuple(x.shape)}")

    b, t, h, d = x.shape
    if d % 2:
        raise ValueError(f"RoPE requires an even head_dim, got {d}")
    half = d // 2
    dev = x.device

    if positions is None:
        pos = torch.arange(t, device=dev, dtype=torch.long).repeat(b)
        max_pos = max(t - 1, 0)
    else:
        p = positions.to(device=dev)
        if p.ndim == 1 and p.numel() == t:
            p = p.repeat(b)
        if p.numel() != b * t:
            raise ValueError(
                f"positions must have T or B*T entries, got shape {tuple(p.shape)} "
                f"for B={b}, T={t}"
            )
        pos = p.reshape(-1).to(torch.long).contiguous()
        max_pos = max(int(pos.max().item()) if pos.numel() else 0, t - 1)

    dt = _table_dtype(x)
    if on_the_fly:
        if inv_freq is None:
            idx = torch.arange(0, d, 2, device=dev, dtype=torch.float64) / d
            inv_freq = (1.0 / (base**idx)).to(dt)
        else:
            inv_freq = inv_freq.to(device=dev, dtype=dt).contiguous()
        if inv_freq.numel() != half:
            raise ValueError(f"inv_freq must have {half} entries, got {inv_freq.numel()}")
        cos = torch.empty(0, device=dev, dtype=dt)
        sin = torch.empty(0, device=dev, dtype=dt)
    else:
        if cos is None or sin is None:
            cos, sin = reference.build_rope_tables(
                max_pos + 1, d, base=base, device=dev, dtype=dt
            )
        else:
            cos = cos.to(device=dev, dtype=dt).contiguous()
            sin = sin.to(device=dev, dtype=dt).contiguous()
            if cos.shape[-1] == d:  # HF-duplicated table
                cos = cos[..., :half].contiguous()
            if sin.shape[-1] == d:
                sin = sin[..., :half].contiguous()
            if cos.shape[-1] != half or sin.shape[-1] != half:
                raise ValueError(
                    f"cos/sin last dim must be {half} (or {d}), got "
                    f"{cos.shape[-1]}/{sin.shape[-1]}"
                )
            if cos.shape[0] <= max_pos or sin.shape[0] <= max_pos:
                raise ValueError(
                    f"cos/sin table has {cos.shape[0]} rows but positions reach {max_pos}"
                )
        inv_freq = torch.empty(0, device=dev, dtype=dt)

    return dict(
        cos=cos,
        sin=sin,
        inv_freq=inv_freq,
        pos=pos,
        layout=layout,
        layout_code=LAYOUTS[layout],
        on_the_fly=on_the_fly,
        squeeze=squeeze,
        b=b,
        t=t,
        h=h,
        d=d,
        half=half,
    )


# ---------------------------------------------------------------------------------------
# Launch helpers
# ---------------------------------------------------------------------------------------
def rope_forward_triton(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    inv_freq: torch.Tensor,
    pos: torch.Tensor,
    layout: str,
    on_the_fly: bool,
    *,
    block_h: int | None = None,
    warps: int | None = None,
) -> torch.Tensor:
    squeeze = x.ndim == 3
    if squeeze:
        x = x.unsqueeze(0)
    b, t, h, d = x.shape
    half = d // 2
    block_h = block_h or block_for(half)
    warps = warps or warps_for(2 * block_h)
    y = torch.empty_like(x)
    rows = b * t * h
    if rows:
        _rope_fwd_kernel[(rows,)](
            x, cos, sin, inv_freq, pos, y,
            d, half, block_h, LAYOUTS[layout], on_the_fly, is_f64(x), h,
            num_warps=warps, num_stages=1,
        )
    return y.squeeze(0) if squeeze else y


def rope_backward_triton(
    dy: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    inv_freq: torch.Tensor,
    pos: torch.Tensor,
    layout: str,
    on_the_fly: bool,
    *,
    block_h: int | None = None,
    warps: int | None = None,
) -> torch.Tensor:
    squeeze = dy.ndim == 3
    if squeeze:
        dy = dy.unsqueeze(0)
    b, t, h, d = dy.shape
    half = d // 2
    block_h = block_h or block_for(half)
    warps = warps or warps_for(2 * block_h)
    dx = torch.empty_like(dy)
    rows = b * t * h
    if rows:
        _rope_bwd_kernel[(rows,)](
            dy, cos, sin, inv_freq, pos, dx,
            d, half, block_h, LAYOUTS[layout], on_the_fly, is_f64(dy), h,
            num_warps=warps, num_stages=1,
        )
    return dx.squeeze(0) if squeeze else dx


# ---------------------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------------------
class _RoPEFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin, inv_freq, pos, layout_code, on_the_fly):
        layout = "interleaved" if layout_code else "split_half"
        x = x.contiguous()
        if triton_active():
            y = rope_forward_triton(x, cos, sin, inv_freq, pos, layout, on_the_fly)
        else:
            y = reference.rope_ref(x, cos, sin, layout, positions=pos)
        ctx.save_for_backward(cos, sin, inv_freq, pos)
        ctx.layout_code = layout_code
        ctx.on_the_fly = on_the_fly
        return y

    @staticmethod
    def backward(ctx, dy):
        cos, sin, inv_freq, pos = ctx.saved_tensors
        layout = "interleaved" if ctx.layout_code else "split_half"
        dy = dy.contiguous()
        if triton_active():
            dx = rope_backward_triton(
                dy, cos, sin, inv_freq, pos, layout, ctx.on_the_fly
            )
        else:
            # R(-theta) == R(theta)^T
            dx = reference.rope_ref(dy, cos, -sin, layout, positions=pos)
        return dx, None, None, None, None, None, None


def rope(
    x: torch.Tensor,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    *,
    layout: str = "interleaved",
    positions: torch.Tensor | None = None,
    inv_freq: torch.Tensor | None = None,
    base: float = 10000.0,
    on_the_fly: bool = False,
) -> torch.Tensor:
    """Apply RoPE to ``x`` of shape ``(B,T,H,D)`` or ``(T,H,D)``.

    Parameters are intentionally explicit: pass precomputed ``cos``/``sin`` tables
    ``(L, D/2)``, or ``on_the_fly=True`` to compute them in-kernel from ``inv_freq``.
    ``positions`` may be ``(T,)`` or ``(B,T)`` and may exceed ``T-1`` when ``cos``/``sin``
    are supplied (KV-cache decode offsets).
    """
    cfg = _prepare(x, cos, sin, inv_freq, positions, layout, on_the_fly, base)
    return _RoPEFunction.apply(
        x, cfg["cos"], cfg["sin"], cfg["inv_freq"], cfg["pos"],
        cfg["layout_code"], cfg["on_the_fly"],
    )


__all__ = ["rope", "rope_forward_triton", "rope_backward_triton", "LAYOUTS"]
