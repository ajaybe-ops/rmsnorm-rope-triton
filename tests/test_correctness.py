"""Numerical correctness: kernels vs a float64 reference.

Every assertion is ``torch.testing.assert_close``.  fp32 uses the spec tolerance
(atol=1e-5, rtol=1e-4).  fp16/bf16 additionally get an explicit 2-ULP-at-max-magnitude
bound; the measured max abs/rel errors are printed by ``test_parity_report``.

The suite runs unchanged on CUDA and through ``TRITON_INTERPRET=1`` on CPU.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

import pytest
import torch

from kernels import build_rope_tables, fused_rmsnorm_rope, rmsnorm, rope
from kernels.reference import (
    fused_ref,
    max_abs_rel,
    rmsnorm_ref,
    rope_ref,
    ulp_tolerance,
)

DTYPES = [torch.float32, torch.bfloat16, torch.float16]
LOW = [torch.bfloat16, torch.float16]
LAYOUTS = ["interleaved", "split_half"]


def _mk(shape, dtype, device, *, weight=True, requires_grad=False, seed=None):
    if seed is None:
        seed = (sum(shape) * 1009 + len(shape)) % 2**31
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(shape, generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    w = None
    if weight:
        w = torch.randn(shape[-1], generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    if requires_grad:
        x.requires_grad_(True)
        if w is not None:
            w.requires_grad_(True)
    return x, w


def _check(out, ref, dtype, label):
    abs_err, rel_err = max_abs_rel(out, ref)
    if dtype == torch.float32:
        torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-4, msg=label)
    else:
        scale = max(ref.abs().max().item(), 1.0)
        tol = ulp_tolerance(dtype, ref, k=2.0)
        torch.testing.assert_close(
            out, ref, atol=tol, rtol=4 * torch.finfo(dtype).eps, msg=label
        )
        assert abs_err <= 2.0 * torch.finfo(dtype).eps * scale, (
            f"{label}: max abs error {abs_err:.3e} exceeds 2 ULP at max magnitude "
            f"({2.0 * torch.finfo(dtype).eps * scale:.3e})"
        )
    return abs_err, rel_err


# ---------------------------------------------------------------------------------------
# RMSNorm
# ---------------------------------------------------------------------------------------
RMS_SHAPES = [
    (1, 1, 1, 64),
    (2, 7, 2, 64),
    (1, 3, 2, 128),
    (1, 2, 2, 256),
    (1, 2, 1, 512),
    (1, 1, 1, 1024),
    (1, 1, 1, 2048),
    (2, 3, 2, 96),
    (1, 5, 1, 160),
    (1, 3, 1, 100),
    (1, 1, 1, 1),
]


@pytest.mark.parametrize("shape", RMS_SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_rmsnorm_forward(shape, dtype, device):
    x, w = _mk(shape, dtype, device)
    out = rmsnorm(x, w)
    ref = rmsnorm_ref(x, w)
    _check(out, ref, dtype, f"rmsnorm fwd {shape} {dtype}")


@pytest.mark.parametrize("shape", [(2, 5, 2, 128), (1, 3, 1, 512), (1, 1, 1, 96)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rmsnorm_backward(shape, dtype, device):
    x, w = _mk(shape, dtype, device, requires_grad=True)
    dy, _ = _mk(shape, dtype, device, weight=False, seed=1)
    y = rmsnorm(x, w)
    gx, gw = torch.autograd.grad(y, (x, w), dy)
    xr, wr = _mk(shape, dtype, device, requires_grad=True)
    yr = rmsnorm_ref(xr, wr)
    rx, rw = torch.autograd.grad(yr, (xr, wr), dy)
    _check(gx, rx, dtype, f"rmsnorm dx {shape} {dtype}")
    _check(gw, rw, dtype, f"rmsnorm dw {shape} {dtype}")


@pytest.mark.parametrize("d", [2048, 4096])
def test_rmsnorm_backward_head_dim(d, device):
    b, t, h = 1, 2, 1
    x, w = _mk((b, t, h, d), torch.float32, device, requires_grad=True)
    dy, _ = _mk((b, t, h, d), torch.float32, device, weight=False, seed=1)
    gx, gw = torch.autograd.grad(rmsnorm(x, w), (x, w), dy)
    xr, wr = _mk((b, t, h, d), torch.float32, device, requires_grad=True)
    rx, rw = torch.autograd.grad(rmsnorm_ref(xr, wr), (xr, wr), dy)
    _check(gx, rx, torch.float32, f"rmsnorm dx D={d}")
    _check(gw, rw, torch.float32, f"rmsnorm dw D={d}")


@pytest.mark.parametrize("eps", [0.0, 1e-8, 1e-2])
def test_rmsnorm_eps_edges(eps, device):
    x, w = _mk((2, 3, 2, 128), torch.float32, device)
    out = rmsnorm(x, w, eps=eps)
    ref = rmsnorm_ref(x, w, eps=eps)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-4)


def test_rmsnorm_zero_input(device):
    x = torch.zeros(2, 3, 2, 128, device=device)
    w = torch.randn(128, device=device)
    out = rmsnorm(x, w)
    assert torch.isfinite(out).all()
    assert out.abs().max().item() == 0.0


def test_rmsnorm_single_token(device):
    x, w = _mk((1, 1, 8, 256), torch.float32, device)
    _check(rmsnorm(x, w), rmsnorm_ref(x, w), torch.float32, "single token")


# ---------------------------------------------------------------------------------------
# RoPE
# ---------------------------------------------------------------------------------------
ROPE_SHAPES = [
    (1, 1, 1, 64),
    (2, 7, 2, 64),
    (1, 3, 2, 128),
    (1, 2, 2, 256),
    (1, 2, 1, 512),
    (1, 1, 1, 1024),
    (1, 1, 1, 2048),
    (2, 3, 2, 96),
    (1, 5, 1, 160),
]


@pytest.mark.parametrize("shape", ROPE_SHAPES)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_rope_forward_shapes(shape, layout, device):
    t, d = shape[1], shape[-1]
    x, _ = _mk(shape, torch.float32, device, weight=False)
    cos, sin = build_rope_tables(t, d, device=device)
    out = rope(x, cos, sin, layout=layout)
    _check(out, rope_ref(x, cos, sin, layout), torch.float32, f"rope {shape} {layout}")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("on_the_fly", [False, True])
def test_rope_dtypes_and_cos_sin(dtype, layout, on_the_fly, device):
    shape = (2, 5, 2, 128)
    t, d = shape[1], shape[-1]
    x, _ = _mk(shape, dtype, device, weight=False)
    cos, sin = build_rope_tables(t, d, device=device)
    out = rope(x, cos, sin, layout=layout, on_the_fly=on_the_fly)
    _check(out, rope_ref(x, cos, sin, layout), dtype,
           f"rope {dtype} {layout} otf={on_the_fly}")


@pytest.mark.parametrize("layout", LAYOUTS)
def test_rope_positions_offset(layout, device):
    b, t, h, d = 2, 5, 2, 128
    offset = 13
    x, _ = _mk((b, t, h, d), torch.float32, device, weight=False)
    cos, sin = build_rope_tables(offset + t, d, device=device)
    pos = (torch.arange(t, device=device) + offset).repeat(b)
    out = rope(x, cos, sin, layout=layout, positions=pos)
    ref = rope_ref(x, cos, sin, layout, positions=pos)
    _check(out, ref, torch.float32, f"rope offset {layout}")


@pytest.mark.parametrize("layout", LAYOUTS)
def test_rope_hf_duplicated_table(layout, device):
    b, t, h, d = 1, 4, 2, 64
    x, _ = _mk((b, t, h, d), torch.float32, device, weight=False)
    cos, sin = build_rope_tables(t, d, device=device)
    out = rope(x, cos.repeat(1, 2), sin.repeat(1, 2), layout=layout)
    _check(out, rope_ref(x, cos, sin, layout), torch.float32, "hf duplicated table")


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("on_the_fly", [False, True])
def test_rope_backward(layout, on_the_fly, device):
    b, t, h, d = 2, 5, 2, 128
    x, _ = _mk((b, t, h, d), torch.float32, device, weight=False, requires_grad=True)
    dy, _ = _mk((b, t, h, d), torch.float32, device, weight=False, seed=1)
    cos, sin = build_rope_tables(t, d, device=device)
    y = rope(x, cos, sin, layout=layout, on_the_fly=on_the_fly)
    (gx,) = torch.autograd.grad(y, x, dy)
    xr, _ = _mk((b, t, h, d), torch.float32, device, weight=False, requires_grad=True)
    (rx,) = torch.autograd.grad(rope_ref(xr, cos, sin, layout), xr, dy)
    _check(gx, rx, torch.float32, f"rope dx {layout} otf={on_the_fly}")


def test_rope_zero_input(device):
    x = torch.zeros(2, 3, 2, 128, device=device)
    cos, sin = build_rope_tables(3, 128, device=device)
    for layout in LAYOUTS:
        out = rope(x, cos, sin, layout=layout)
        assert out.abs().max().item() == 0.0


# ---------------------------------------------------------------------------------------
# Fused RMSNorm -> RoPE
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("shape", ROPE_SHAPES)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_fused_forward_shapes(shape, layout, device):
    b, t, h, d = shape
    x, w = _mk(shape, torch.float32, device)
    cos, sin = build_rope_tables(t, d, device=device)
    out = fused_rmsnorm_rope(x, w, cos, sin, layout=layout)
    _check(out, fused_ref(x, w, cos, sin, layout=layout), torch.float32,
           f"fused {shape} {layout}")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("on_the_fly", [False, True])
def test_fused_dtypes_and_cos_sin(dtype, layout, on_the_fly, device):
    b, t, h, d = 2, 5, 2, 128
    x, w = _mk((b, t, h, d), dtype, device)
    cos, sin = build_rope_tables(t, d, device=device)
    out = fused_rmsnorm_rope(x, w, cos, sin, layout=layout, on_the_fly=on_the_fly)
    _check(out, fused_ref(x, w, cos, sin, layout=layout), dtype,
           f"fused {dtype} {layout} otf={on_the_fly}")


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("on_the_fly", [False, True])
def test_fused_backward(layout, on_the_fly, device):
    b, t, h, d = 2, 5, 2, 128
    x, w = _mk((b, t, h, d), torch.float32, device, requires_grad=True)
    dy, _ = _mk((b, t, h, d), torch.float32, device, weight=False, seed=1)
    cos, sin = build_rope_tables(t, d, device=device)
    y = fused_rmsnorm_rope(x, w, cos, sin, layout=layout, on_the_fly=on_the_fly)
    gx, gw = torch.autograd.grad(y, (x, w), dy)
    xr, wr = _mk((b, t, h, d), torch.float32, device, requires_grad=True)
    rx, rw = torch.autograd.grad(
        fused_ref(xr, wr, cos, sin, layout=layout), (xr, wr), dy
    )
    _check(gx, rx, torch.float32, f"fused dx {layout} otf={on_the_fly}")
    _check(gw, rw, torch.float32, f"fused dw {layout} otf={on_the_fly}")


@pytest.mark.parametrize("d", [1024, 2048, 4096])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_fused_backward_head_dim_sweep(d, layout, device):
    """Exercises the multi-tile dw path (D > 1024) and both store layouts."""
    b, t, h = 1, 2, 1
    x, w = _mk((b, t, h, d), torch.float32, device, requires_grad=True)
    dy, _ = _mk((b, t, h, d), torch.float32, device, weight=False, seed=1)
    cos, sin = build_rope_tables(t, d, device=device)
    y = fused_rmsnorm_rope(x, w, cos, sin, layout=layout)
    gx, gw = torch.autograd.grad(y, (x, w), dy)
    xr, wr = _mk((b, t, h, d), torch.float32, device, requires_grad=True)
    rx, rw = torch.autograd.grad(fused_ref(xr, wr, cos, sin, layout=layout), (xr, wr), dy)
    _check(gx, rx, torch.float32, f"fused dx D={d} {layout}")
    _check(gw, rw, torch.float32, f"fused dw D={d} {layout}")


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("on_the_fly", [False, True])
def test_fused_positions_offset(layout, on_the_fly, device):
    """KV-cache decode: positions that start at a non-zero offset."""
    b, t, h, d = 1, 4, 2, 128
    offset = 9
    x, w = _mk((b, t, h, d), torch.float32, device)
    cos, sin = build_rope_tables(offset + t, d, device=device)
    pos = torch.arange(t, device=device) + offset
    out = fused_rmsnorm_rope(x, w, cos, sin, layout=layout, positions=pos,
                             on_the_fly=on_the_fly)
    ref = fused_ref(x, w, cos, sin, layout=layout, positions=pos)
    _check(out, ref, torch.float32, f"fused offset {layout} otf={on_the_fly}")


@pytest.mark.parametrize("eps", [0.0, 1e-8, 1e-2])
def test_fused_eps_edges(eps, device):
    b, t, h, d = 1, 3, 2, 128
    x, w = _mk((b, t, h, d), torch.float32, device)
    cos, sin = build_rope_tables(t, d, device=device)
    out = fused_rmsnorm_rope(x, w, cos, sin, eps=eps)
    ref = fused_ref(x, w, cos, sin, eps=eps)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-4)


def test_fused_zero_input(device):
    b, t, h, d = 2, 3, 2, 128
    x = torch.zeros(b, t, h, d, device=device)
    w = torch.randn(d, device=device)
    cos, sin = build_rope_tables(t, d, device=device)
    for layout in LAYOUTS:
        out = fused_rmsnorm_rope(x, w, cos, sin, layout=layout)
        assert out.abs().max().item() == 0.0


# ---------------------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------------------
def test_runs_real_triton_kernels():
    """Guard against the suite silently exercising the PyTorch fallback.

    conftest sets TRITON_INTERPRET=1 when there is no CUDA device, so this must be true
    on both a GPU host and a CPU-only checkout that installed Triton.
    """
    from kernels._utils import triton_active

    assert triton_active(), (
        "kernels are falling back to PyTorch; set TRITON_INTERPRET=1 on CPU "
        "or run on a CUDA device"
    )


def test_determinism_bit_exact(device):
    b, t, h, d = 2, 7, 2, 128
    x, w = _mk((b, t, h, d), torch.float32, device)
    cos, sin = build_rope_tables(t, d, device=device)
    for fn in (
        lambda: rmsnorm(x, w),
        lambda: rope(x, cos, sin, layout="interleaved"),
        lambda: fused_rmsnorm_rope(x, w, cos, sin, layout="interleaved"),
    ):
        a = fn()
        for _ in range(3):
            b_ = fn()
            assert torch.equal(a, b_), "non-deterministic forward output"

    dy, _ = _mk((b, t, h, d), torch.float32, device, weight=False, seed=1)

    def grads(fn):
        xb = x.detach().clone().requires_grad_(True)
        wb = w.detach().clone().requires_grad_(True)
        y = fn(xb, wb)
        return torch.autograd.grad(y, (xb, wb), dy)

    for fn in (
        lambda a, c: rmsnorm(a, c),
        lambda a, c: fused_rmsnorm_rope(a, c, cos, sin, layout="split_half"),
    ):
        gx, gw = grads(fn)
        for _ in range(3):
            gx2, gw2 = grads(fn)
            assert torch.equal(gx, gx2), "non-deterministic dx"
            assert torch.equal(gw, gw2), "non-deterministic dw"


# ---------------------------------------------------------------------------------------
# Machine-readable parity table (the numbers quoted in README / ANALYSIS)
# ---------------------------------------------------------------------------------------
def test_parity_report(device, capsys):
    rows = []
    for dtype in DTYPES:
        for kind in ("rmsnorm", "rope", "fused"):
            if kind == "rope":
                shape = (2, 5, 2, 128)
                x, w = _mk(shape, dtype, device, weight=False)
                cos, sin = build_rope_tables(shape[1], shape[-1], device=device)
                out = rope(x, cos, sin, layout="interleaved")
                ref = rope_ref(x, cos, sin, "interleaved")
            else:
                shape = (2, 5, 2, 128)
                x, w = _mk(shape, dtype, device)
                cos, sin = build_rope_tables(shape[1], shape[-1], device=device)
                if kind == "rmsnorm":
                    out = rmsnorm(x, w)
                    ref = rmsnorm_ref(x, w)
                else:
                    out = fused_rmsnorm_rope(x, w, cos, sin)
                    ref = fused_ref(x, w, cos, sin)
            a, r = _check(out, ref, dtype, f"{kind} {dtype}")
            scale = max(ref.abs().max().item(), 1e-12)
            sig = ref.abs() > 1e-3 * scale
            if sig.any():
                rel_sig = ((out.double() - ref.double()).abs()[sig] / ref.double().abs()[sig]).max().item()
            else:
                rel_sig = 0.0
            ulp_max = a / (torch.finfo(dtype).eps * scale)
            rows.append((kind, str(dtype).replace("torch.", ""), a, r, rel_sig, ulp_max))

    print("\nkind     dtype     max_abs      max_rel     rel(|x|>1e-3 max)  ULP@max")
    for kind, dt, a, r, rs, u in rows:
        print(f"{kind:8s} {dt:9s} {a:.3e}  {r:.3e}  {rs:.3e}          {u:.2f}")

    if os.environ.get("WRITE_PARITY") == "1":
        path = Path(__file__).resolve().parent.parent / "benchmarks" / "results" / "parity.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["device", "op", "dtype", "max_abs", "max_rel", "max_rel_sig", "ulp_at_max"])
            for kind, dt, a, r, rs, u in rows:
                wr.writerow([device, kind, dt, f"{a:.9e}", f"{r:.9e}", f"{rs:.9e}", f"{u:.3f}"])
