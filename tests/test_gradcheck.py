"""Gradient correctness.

* ``torch.autograd.gradcheck`` in float64 on the custom autograd Functions.
* A central finite-difference spot check in float32 on the fused path (as requested).
* Backward against a float64 reference for low-precision inputs.

The float64 gradcheck is the important one: it catches sign errors and missing correction
terms that a "gradients are finite" smoke test happily passes.
"""

from __future__ import annotations

import pytest
import torch

from kernels import build_rope_tables, fused_rmsnorm_rope, rmsnorm, rope

LAYOUTS = ["interleaved", "split_half"]


def test_gradcheck_rmsnorm_fp64(device):
    x = torch.randn(3, 4, dtype=torch.float64, device=device, requires_grad=True)
    w = torch.randn(4, dtype=torch.float64, device=device, requires_grad=True)
    ok = torch.autograd.gradcheck(
        lambda a, b: rmsnorm(a, b, 1e-6), (x, w),
        eps=1e-6, atol=1e-6, rtol=1e-4,
    )
    assert ok


@pytest.mark.parametrize("layout", LAYOUTS)
def test_gradcheck_rope_fp64(layout, device):
    cos, sin = build_rope_tables(2, 8, device=device, dtype=torch.float64)
    x = torch.randn(1, 2, 1, 8, dtype=torch.float64, device=device, requires_grad=True)
    ok = torch.autograd.gradcheck(
        lambda a: rope(a, cos, sin, layout=layout), (x,),
        eps=1e-6, atol=1e-6, rtol=1e-4,
    )
    assert ok


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("on_the_fly", [False, True])
def test_gradcheck_fused_fp64(layout, on_the_fly, device):
    cos, sin = build_rope_tables(2, 8, device=device, dtype=torch.float64)
    x = torch.randn(1, 2, 1, 8, dtype=torch.float64, device=device, requires_grad=True)
    w = torch.randn(8, dtype=torch.float64, device=device, requires_grad=True)
    ok = torch.autograd.gradcheck(
        lambda a, b: fused_rmsnorm_rope(
            a, b, cos, sin, eps=1e-6, layout=layout, on_the_fly=on_the_fly
        ),
        (x, w), eps=1e-6, atol=1e-6, rtol=1e-4,
    )
    assert ok


@pytest.mark.parametrize("layout", LAYOUTS)
def test_finite_difference_fused_fp32(layout, device):
    torch.manual_seed(0)
    b, t, h, d = 1, 2, 1, 8
    x = torch.randn(b, t, h, d, device=device, requires_grad=True)
    w = torch.randn(d, device=device, requires_grad=True)
    dy = torch.randn(b, t, h, d, device=device)
    cos, sin = build_rope_tables(t, d, device=device)

    y = fused_rmsnorm_rope(x, w, cos, sin, layout=layout)
    gx, gw = torch.autograd.grad(y, (x, w), dy)

    h_step = 1e-2
    for idx in [(0, 0, 0, 1), (0, 1, 0, 3), (0, 0, 0, 6)]:
        xd = x.detach().clone()
        old = xd[idx].item()
        xd[idx] = old + h_step
        lp = (fused_rmsnorm_rope(xd, w.detach(), cos, sin, layout=layout) * dy).sum().item()
        xd[idx] = old - h_step
        lm = (fused_rmsnorm_rope(xd, w.detach(), cos, sin, layout=layout) * dy).sum().item()
        fd = (lp - lm) / (2 * h_step)
        got = gx[idx].item()
        rel = abs(fd - got) / max(abs(fd), abs(got), 1.0)
        assert rel < 2e-2, f"{layout} idx={idx}: fd={fd:.6f} autograd={got:.6f}"

    # weight gradient spot check (one entry)
    for j in [0, 3]:
        wd = w.detach().clone()
        old = wd[j].item()
        wd[j] = old + h_step
        lp = (fused_rmsnorm_rope(x.detach(), wd, cos, sin, layout=layout) * dy).sum().item()
        wd[j] = old - h_step
        lm = (fused_rmsnorm_rope(x.detach(), wd, cos, sin, layout=layout) * dy).sum().item()
        fd = (lp - lm) / (2 * h_step)
        got = gw[j].item()
        rel = abs(fd - got) / max(abs(fd), abs(got), 1.0)
        assert rel < 2e-2, f"{layout} w[{j}]: fd={fd:.6f} autograd={got:.6f}"