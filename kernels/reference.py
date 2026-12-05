"""Pure-PyTorch references and the CPU fallback.

Two different things live here on purpose:

* ``*_ref`` functions do the arithmetic in float64 and cast the result to the input
  dtype.  Tests compare kernels against these; that makes the fp32 tolerance meaningful
  instead of comparing a kernel to another fp32 rounding.
* ``*_torch`` functions mirror the kernel's accumulation policy (fp32 for fp16/bf16).
  They are the eager baseline in benchmarks and the fallback when neither CUDA nor the
  Triton interpreter is available.

RoPE tables always have shape ``(L, head_dim // 2)``.  Both layouts use the same
frequencies; only the pairing of elements differs.
"""

from __future__ import annotations

import math

import torch


# ---------------------------------------------------------------------------------------
# RMSNorm
# ---------------------------------------------------------------------------------------
def rmsnorm_ref(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """float64 reference, cast back to x.dtype."""
    xd = x.double()
    rstd = torch.rsqrt(xd.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xd * rstd * w.double()).to(x.dtype)


def rmsnorm_torch(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Eager composition, same accumulation dtype as the kernel (fp32 unless f64)."""
    xf = x.double() if x.dtype == torch.float64 else x.float()
    wf = w.double() if x.dtype == torch.float64 else w.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rstd * wf).to(x.dtype)


def rmsnorm_torch_backward(
    dy: torch.Tensor, x: torch.Tensor, w: torch.Tensor, rstd: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = torch.float64 if x.dtype == torch.float64 else torch.float32
    xf, dyf, wf = x.to(dt), dy.to(dt), w.to(dt)
    dot = (dyf * wf * xf).mean(dim=-1, keepdim=True)
    dx = rstd.to(dt) * (dyf * wf - rstd.to(dt).pow(2) * xf * dot)
    d = x.shape[-1]
    dw = (dyf * xf * rstd.to(dt).reshape(-1, *([1] * (x.ndim - 1)))).reshape(-1, d).sum(0)
    return dx.to(x.dtype), dw.to(w.dtype)


# ---------------------------------------------------------------------------------------
# RoPE
# ---------------------------------------------------------------------------------------
def build_rope_tables(
    length: int,
    head_dim: int,
    base: float = 10000.0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    if head_dim % 2:
        raise ValueError(f"RoPE needs an even head_dim, got {head_dim}")
    inv_freq = 1.0 / (
        base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    t = torch.arange(length, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def _rope_index(
    positions: torch.Tensor | None, batch: int, seq: int, device: torch.device
) -> torch.Tensor:
    if positions is None:
        return torch.arange(seq, device=device, dtype=torch.long).repeat(batch)
    return positions.reshape(-1).to(device=device, dtype=torch.long)


def _rope_tables_for(
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor | None,
    batch: int,
    seq: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    half = cos.shape[-1]
    idx = _rope_index(positions, batch, seq, cos.device)
    c = cos.index_select(0, idx).reshape(batch, seq, 1, half)
    s = sin.index_select(0, idx).reshape(batch, seq, 1, half)
    return c, s


def rope_ref(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    layout: str = "interleaved",
    positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """float64 reference for both layouts, cast back to x.dtype."""
    xd = x.double()
    squeeze = xd.ndim == 3
    if squeeze:
        xd = xd.unsqueeze(0)
    b, t, h, d = xd.shape
    c, s = _rope_tables_for(cos, sin, positions, b, t)
    if layout == "interleaved":
        x0 = xd[..., 0::2]
        x1 = xd[..., 1::2]
        y0 = x0 * c - x1 * s
        y1 = x0 * s + x1 * c
        y = torch.stack((y0, y1), dim=-1).reshape(b, t, h, d)
    elif layout == "split_half":
        half = d // 2
        x0 = xd[..., :half]
        x1 = xd[..., half:]
        y = torch.cat((x0 * c - x1 * s, x1 * c + x0 * s), dim=-1)
    else:
        raise ValueError(f"unknown layout {layout!r}")
    if squeeze:
        y = y.squeeze(0)
    return y.to(x.dtype)


def rope_ref_f64(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    layout: str = "interleaved",
    positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Same as rope_ref but never casts (used by gradcheck)."""
    xd = x.double()
    squeeze = xd.ndim == 3
    if squeeze:
        xd = xd.unsqueeze(0)
    b, t, h, d = xd.shape
    c, s = _rope_tables_for(cos, sin, positions, b, t)
    if layout == "interleaved":
        x0, x1 = xd[..., 0::2], xd[..., 1::2]
        y = torch.stack((x0 * c - x1 * s, x0 * s + x1 * c), dim=-1).reshape(b, t, h, d)
    else:
        half = d // 2
        x0, x1 = xd[..., :half], xd[..., half:]
        y = torch.cat((x0 * c - x1 * s, x1 * c + x0 * s), dim=-1)
    return y.squeeze(0) if squeeze else y


# ---------------------------------------------------------------------------------------
# Fused RMSNorm -> RoPE
# ---------------------------------------------------------------------------------------
def fused_ref(
    x: torch.Tensor,
    w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
    layout: str = "interleaved",
    positions: torch.Tensor | None = None,
) -> torch.Tensor:
    n = rmsnorm_ref(x, w, eps)
    return rope_ref(n, cos, sin, layout, positions)


def fused_torch(
    x: torch.Tensor,
    w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
    layout: str = "interleaved",
    positions: torch.Tensor | None = None,
) -> torch.Tensor:
    n = rmsnorm_torch(x, w, eps)
    return rope_ref(n, cos, sin, layout, positions)


# ---------------------------------------------------------------------------------------
# Utilities shared by tests / analysis
# ---------------------------------------------------------------------------------------
def max_abs_rel(out: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    diff = (out.double() - ref.double()).abs()
    denom = ref.double().abs().clamp_min(1e-12)
    return (
        diff.max().item() if diff.numel() else 0.0,
        (diff / denom).max().item() if diff.numel() else 0.0,
    )


def ulp_tolerance(dtype: torch.dtype, ref: torch.Tensor, k: float = 2.0) -> float:
    """k-ULP-ish absolute tolerance scaled to the reference's largest magnitude."""
    if dtype == torch.float32:
        return 1e-5
    eps = torch.finfo(dtype).eps
    scale = ref.double().abs().max().item()
    return k * eps * max(scale, 1e-6)


def human_bytes(n: int) -> str:
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    v = float(n)
    for u in units:
        if v < 1024 or u == units[-1]:
            return f"{v:.2f} {u}"
        v /= 1024
    return f"{n} B"


def bytes_for(numel: int, itemsize: int) -> str:
    return human_bytes(numel * itemsize)


__all__ = [
    "rmsnorm_ref",
    "rmsnorm_torch",
    "rmsnorm_torch_backward",
    "build_rope_tables",
    "rope_ref",
    "rope_ref_f64",
    "fused_ref",
    "fused_torch",
    "max_abs_rel",
    "ulp_tolerance",
]


# Silence an unused import warning while keeping math available for ad-hoc use.
_ = math
