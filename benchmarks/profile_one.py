"""Run exactly one op a few times, for ncu / nsys capture.

Examples::

    ncu --set full --launch-skip 1 --launch-count 1 \
        -o benchmarks/results/ncu/rmsnorm_triton \
        python benchmarks/profile_one.py --op rmsnorm --impl triton --shape 8,512,16,2048

    nsys profile -o benchmarks/results/nsys_decode \
        python benchmarks/profile_one.py --op rmsnorm --shape 1,1,16,2048 --iters 100
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch.nn.functional as F

from kernels import build_rope_tables, fused_rmsnorm_rope, rmsnorm, rope


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", choices=["rmsnorm", "rope", "fused"], required=True)
    ap.add_argument("--impl", choices=["triton", "native", "eager"], default="triton")
    ap.add_argument("--mode", choices=["fwd", "fwd_bwd"], default="fwd")
    ap.add_argument("--shape", default="8,512,16,2048")
    ap.add_argument("--dtype", default="bf16", choices=["fp32", "bf16", "fp16"])
    ap.add_argument("--layout", default="interleaved", choices=["interleaved", "split_half"])
    ap.add_argument("--on-the-fly", action="store_true")
    ap.add_argument("--iters", type=int, default=3)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("profile_one.py needs CUDA (ncu/nsys cannot profile the interpreter)")
    b, t, h, d = (int(v) for v in args.shape.split(","))
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[args.dtype]
    dev = "cuda"
    x = torch.randn(b, t, h, d, device=dev, dtype=dtype)
    w = torch.randn(d, device=dev, dtype=dtype)
    dy = torch.randn_like(x)
    cos, sin = build_rope_tables(t, d, device=dev)

    if args.op == "rmsnorm":
        if args.impl == "triton":
            fwd = lambda a, bw: rmsnorm(a, bw)
        elif args.impl == "native":
            fwd = lambda a, bw: F.rms_norm(a, (d,), bw, 1e-6)
        else:
            fwd = lambda a, bw: a * torch.rsqrt(a.pow(2).mean(-1, keepdim=True) + 1e-6) * bw
    elif args.op == "rope":
        if args.impl == "triton":
            fwd = lambda a, bw: rope(a, cos, sin, layout=args.layout, on_the_fly=args.on_the_fly)
        else:
            from benchmarks.bench import rope_eager

            fwd = lambda a, bw: rope_eager(a, cos, sin, args.layout)
    else:
        if args.impl == "triton":
            fwd = lambda a, bw: fused_rmsnorm_rope(
                a, bw, cos, sin, layout=args.layout, on_the_fly=args.on_the_fly
            )
        elif args.impl == "native":
            from benchmarks.bench import rope_eager

            fwd = lambda a, bw: rope_eager(F.rms_norm(a, (d,), bw, 1e-6), cos, sin, args.layout)
        else:
            from benchmarks.bench import rope_eager, rmsnorm_eager

            fwd = lambda a, bw: rope_eager(rmsnorm_eager(a, bw), cos, sin, args.layout)

    for _ in range(args.iters):
        if args.mode == "fwd":
            fwd(x, w)
        else:
            xb = x.detach().requires_grad_(True)
            wb = w.detach().requires_grad_(True)
            y = fwd(xb, wb)
            torch.autograd.grad(y, (xb, wb), dy)
    torch.cuda.synchronize()
    print(f"ran {args.op}/{args.impl}/{args.mode} {args.shape} {args.dtype} x{args.iters}")


if __name__ == "__main__":
    main()
