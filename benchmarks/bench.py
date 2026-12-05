"""Shape x dtype x implementation benchmark for RMSNorm / RoPE / fused.

Protocol (enforced, not aspirational)
-------------------------------------
* ``torch.cuda.Event`` around every timed call; ``torch.cuda.synchronize`` before and
  after the timed region.
* 25 warmup iters (compile/warmup happens before timing), 200 measured iters by default.
* median, p5 and p95 reported; no ``time.time()``, no missing sync.
* Effective bandwidth = algorithmic bytes moved / median time, compared with the card's
  peak HBM bandwidth from the spec constants in ``GPUS``.
* Baselines: eager composition, ATen ``F.rms_norm`` where it exists, and
  ``torch.compile`` (inductor) of the same composition.

Outputs
-------
``benchmarks/results/bench_<gpu>.csv``  one row per (op, shape, dtype, impl)
``benchmarks/results/bench_<gpu>.json`` device + version metadata
``benchmarks/results/config_sweep_<gpu>.csv`` with ``--config-sweep``
    (BLOCK x num_warps x num_stages, one achieved GB/s per config)

Two-GPU run
-----------
The CSV is keyed on the device name (``H100``, ``A100``, ``RTX4090``, ``L4``, ``T4``), so
the same command on a second host writes a separate file and ``roofline.py`` plots each
against its own peak.  ``--device`` selects the CUDA device index.  No two-GPU data is
included in this checkout because it was produced without a GPU at all; see README.

Usage
-----
    python benchmarks/bench.py --quick
    python benchmarks/bench.py --ops rmsnorm_fwd fused_fwd --dtypes bf16
    python benchmarks/bench.py --config-sweep
    python benchmarks/bench.py --dry-run          # case matrix, no CUDA needed
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kernels import build_rope_tables, fused_rmsnorm_rope, rmsnorm, rope

try:
    import torch.nn.functional as F

    HAS_NATIVE_RMS = hasattr(F, "rms_norm")
except Exception:  # pragma: no cover
    F = None
    HAS_NATIVE_RMS = False

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover
    HAS_TRITON = False

OUT = ROOT / "benchmarks" / "results"

# Peak spec-sheet numbers.  Sources: NVIDIA product briefs / whitepapers.  These are used
# only to normalise measured throughput; no measured number is copied from them.
GPUS = {
    "A100": dict(bw=1555e9, dense_bf16=312e12, fp32=19.5e12),
    "H100": dict(bw=3350e9, dense_bf16=989e12, fp32=67.0e12),
    "RTX 4090": dict(bw=1008e9, dense_bf16=165.2e12, fp32=82.6e12),
    "L4": dict(bw=300e9, dense_bf16=121e12, fp32=30.3e12),
    "T4": dict(bw=320e9, dense_bf16=65e12, fp32=8.1e12),
}

OPS = [
    "rmsnorm_fwd",
    "rmsnorm_fwd_bwd",
    "rope_fwd",
    "rope_fwd_bwd",
    "fused_fwd",
    "fused_fwd_bwd",
]

SHAPES = [
    # regime, (B, T, H, D)
    ("decode", (1, 1, 16, 2048)),
    ("decode", (1, 4, 32, 2048)),
    ("decode", (1, 16, 16, 2048)),
    ("prefill", (8, 512, 16, 2048)),
    ("prefill", (4, 1024, 8, 2048)),
    ("prefill", (2, 2048, 8, 1024)),
    ("prefill", (1, 4096, 8, 512)),
]

D_SWEEP = [(1, 128, 8, d) for d in (64, 128, 256, 512, 1024, 2048)]

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
IMPLS = ["triton", "native", "eager", "inductor"]


@dataclass
class Case:
    regime: str
    shape: tuple
    dtype: torch.dtype
    layout: str = "interleaved"
    on_the_fly: bool = False

    @property
    def name(self) -> str:
        b, t, h, d = self.shape
        return f"B{b}_T{t}_H{h}_D{d}"


def pick_gpu(name: str) -> tuple[str, dict]:
    for key, spec in GPUS.items():
        if key.lower() in name.lower():
            return key, spec
    # Unknown card: use the closest card by name heuristics, but make it loud.
    print(f"WARNING: no spec entry for {name!r}; using RTX 4090 constants", file=sys.stderr)
    return "unknown", GPUS["RTX 4090"]


# ---------------------------------------------------------------------------------------
# Traffic / FLOP accounting
# ---------------------------------------------------------------------------------------
def flops_per_elem(op: str) -> float:
    base = op.replace("_fwd_bwd", "").replace("_fwd", "")
    fwd = {"rmsnorm": 4.0, "rope": 3.0, "fused": 7.0}[base]
    if not op.endswith("_fwd_bwd"):
        return fwd
    bwd = {"rmsnorm": 10.0, "rope": 3.0, "fused": 13.0}[base]
    return fwd + bwd


def traffic_bytes(op: str, b: int, t: int, h: int, d: int, itemsize: int,
                  on_the_fly: bool = False) -> int:
    """Algorithmic HBM traffic, in bytes, for one forward or fwd+bwd call.

    Assumptions (stated in ANALYSIS.md):
    * the cos/sin table is small enough to stay hot in L2, so its HBM cost is one
      ``(T, D/2)`` fp32 pass, not one pass per head;
    * the weight vector is read once per row from L2/L1, not counted per row;
    * ``dw`` partials are ``splits * D`` fp32 -- negligible next to the activations.
    """
    n = b * t * h * d
    rows = b * t * h
    pos_bytes = 8 * b * t  # int64 position per token, read per launch
    weight_bytes = d * itemsize  # read once per launch, then L1/L2 resident
    # dw partials: write splits*D fp32, read them back in torch.sum, write D
    rows_per = min(128, max(1, 1 << max(0, (rows - 1).bit_length()))) if rows else 1
    splits = -(-rows // rows_per)
    dw_bytes = 2 * splits * d * 4 + d * 4
    if op.startswith("rmsnorm"):
        fwd = 2 * n * itemsize + 4 * rows + weight_bytes
        if op.endswith("_fwd_bwd"):
            # fwd: read x, write y/rstd.  bwd: dx kernel reads x,dy,w and writes dx;
            # the deterministic dw kernel reads x,dy,rstd again -> 5*N*s for backward.
            return fwd + 5 * n * itemsize + 8 * rows + weight_bytes + dw_bytes
        return fwd
    if op.startswith("rope"):
        tab = (0 if on_the_fly else 4 * t * (d // 2) * 4) + \
              ((d // 2) * 4 if on_the_fly else 0) + pos_bytes
        fwd = 2 * n * itemsize + tab
        if op.endswith("_fwd_bwd"):
            return fwd + 2 * n * itemsize + tab
        return fwd
    tab = (0 if on_the_fly else 4 * t * (d // 2) * 4) + \
          ((d // 2) * 4 if on_the_fly else 0) + pos_bytes
    fwd = 2 * n * itemsize + 4 * rows + weight_bytes + tab
    if op.endswith("_fwd_bwd"):
        # dx kernel: read x,dy,w,rstd + write dx; dw kernel: read x,dy,rstd again.
        return fwd + 5 * n * itemsize + 8 * rows + weight_bytes + 2 * tab + dw_bytes
    return fwd


def peak_for(spec: dict, dtype: torch.dtype) -> float:
    return spec["fp32"] if dtype == torch.float32 else spec["dense_bf16"]


# ---------------------------------------------------------------------------------------
# Eager baselines
# ---------------------------------------------------------------------------------------
def rmsnorm_eager(x, w, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * w


def rope_eager(x, cos, sin, layout="interleaved", positions=None):
    b, t, h, d = x.shape
    if positions is None:
        idx = torch.arange(t, device=x.device, dtype=torch.long).repeat(b)
    else:
        idx = positions.reshape(-1)
    c = cos.index_select(0, idx).reshape(b, t, 1, d // 2)
    s = sin.index_select(0, idx).reshape(b, t, 1, d // 2)
    if layout == "interleaved":
        x0, x1 = x[..., 0::2], x[..., 1::2]
        y = torch.stack((x0 * c - x1 * s, x0 * s + x1 * c), dim=-1)
        return y.reshape(b, t, h, d)
    half = d // 2
    x0, x1 = x[..., :half], x[..., half:]
    return torch.cat((x0 * c - x1 * s, x1 * c + x0 * s), dim=-1)


def rmsnorm_native(x, w, eps=1e-6):
    return F.rms_norm(x, (x.shape[-1],), w, eps)


# ---------------------------------------------------------------------------------------
# Runner construction
# ---------------------------------------------------------------------------------------
def build_forward(op, impl, t):
    x, w, cos, sin, pos, layout, otf = (
        t["x"], t["w"], t["cos"], t["sin"], t["pos"], t["layout"], t["on_the_fly"]
    )
    if op.startswith("rmsnorm"):
        if impl == "triton":
            return lambda a, b: rmsnorm(a, b)
        if impl == "native":
            return lambda a, b: rmsnorm_native(a, b)
        return lambda a, b: rmsnorm_eager(a, b)
    if op.startswith("rope"):
        if impl == "triton":
            return lambda a, b: rope(a, cos, sin, layout=layout, on_the_fly=otf)
        return lambda a, b: rope_eager(a, cos, sin, layout, pos if pos is not None else None)
    if impl == "triton":
        return lambda a, b: fused_rmsnorm_rope(
            a, b, cos, sin, layout=layout, on_the_fly=otf
        )
    if impl == "native":
        return lambda a, b: rope_eager(
            rmsnorm_native(a, b), cos, sin, layout, pos if pos is not None else None
        )
    return lambda a, b: rope_eager(
        rmsnorm_eager(a, b), cos, sin, layout, pos if pos is not None else None
    )


class Runner:
    def __init__(self, op, impl, tensors):
        self.op = op
        self.impl = impl
        self.t = tensors
        self.fwd = build_forward(op, impl, tensors)
        if impl == "inductor":
            self.fwd = torch.compile(self.fwd, dynamic=False, fullgraph=False)
        self.needs_grad = op.endswith("_fwd_bwd")

    def run(self):
        t = self.t
        if not self.needs_grad:
            return self.fwd(t["x"], t["w"])
        xb = t["x"].detach().requires_grad_(True)
        if self.op.startswith("rope"):
            y = self.fwd(xb, None)
            return torch.autograd.grad(y, xb, t["dy"])
        wb = t["w"].detach().requires_grad_(True)
        y = self.fwd(xb, wb)
        return torch.autograd.grad(y, (xb, wb), t["dy"])


# ---------------------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------------------
def time_runner(runner: Runner, warmup: int, iters: int) -> dict:
    for _ in range(warmup):
        runner.run()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        runner.run()
        ends[i].record()
    torch.cuda.synchronize()

    times = [s.elapsed_time(e) for s, e in zip(starts, ends)]
    times.sort()
    n = len(times)
    return {
        "median_ms": statistics.median(times),
        "p5_ms": times[max(0, int(0.05 * n) - 1)],
        "p95_ms": times[min(n - 1, int(0.95 * n))],
        "min_ms": times[0],
        "n": n,
    }


# ---------------------------------------------------------------------------------------
# Case data
# ---------------------------------------------------------------------------------------
def make_tensors(case: Case, device: str, seed: int = 0):
    b, t_, h, d = case.shape
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(case.shape, generator=g, dtype=torch.float32).to(device=device, dtype=case.dtype)
    w = torch.randn(d, generator=g, dtype=torch.float32).to(device=device, dtype=case.dtype)
    dy = torch.randn(case.shape, generator=g, dtype=torch.float32).to(device=device, dtype=case.dtype)
    # Always build the tables: Triton may ignore them with on_the_fly, but the eager and
    # inductor baselines still need them.  Keeping the same tensors makes the comparison
    # about kernels, not about who got a cheaper input representation.
    cos, sin = build_rope_tables(t_, d, device=device)
    pos = torch.arange(t_, device=device, dtype=torch.long).repeat(b)
    return dict(x=x, w=w, dy=dy, cos=cos, sin=sin, pos=pos,
                layout=case.layout, on_the_fly=case.on_the_fly)


# ---------------------------------------------------------------------------------------
# Config sweep (autotune landscape)
# ---------------------------------------------------------------------------------------
def config_sweep(device: str, dtype: torch.dtype, d_values, iters: int):
    from kernels.rmsnorm import _rmsnorm_fwd_kernel

    rows = []
    for d in d_values:
        x = torch.randn((1, 128, 8, d), device=device, dtype=dtype)
        w = torch.randn(d, device=device, dtype=dtype)
        y = torch.empty_like(x)
        rstd = torch.empty(x.shape[:-1], device=device, dtype=torch.float32)
        n_rows = x.numel() // d
        for block in (256, 512, 1024, 2048, 4096, 8192):
            for warps in (4, 8, 16):
                if warps * 32 * 8 > block * 4:
                    continue
                for stages in (1, 2, 3):
                    try:
                        # Call the kernel, not the public wrapper: the wrapper allocates
                        # y/rstd every call and that allocation would be timed.
                        def run(block=block, warps=warps, stages=stages):
                            _rmsnorm_fwd_kernel[(n_rows,)](
                                x, w, y, rstd, N=d, eps=1e-6, F64=False, BLOCK=block,
                                num_warps=warps, num_stages=stages,
                            )
                        for _ in range(10):
                            run()
                        torch.cuda.synchronize()
                        starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
                        ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
                        for i in range(iters):
                            starts[i].record(); run(); ends[i].record()
                        torch.cuda.synchronize()
                        ts = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
                        med = statistics.median(ts)
                        nbytes = 2 * x.numel() * x.element_size()
                        gbps = nbytes / (med * 1e-3) / 1e9
                        rows.append(dict(d=d, block=block, num_warps=warps,
                                         num_stages=stages, median_ms=med, gbps=gbps))
                        print(f"  D={d:5d} BLOCK={block:5d} warps={warps:2d} "
                              f"stages={stages} {med*1e3:8.2f} us  {gbps:7.1f} GB/s")
                    except Exception as exc:  # compile failure for a bad config
                        print(f"  D={d} BLOCK={block} warps={warps} stages={stages}: {exc}",
                              file=sys.stderr)
    return rows


# ---------------------------------------------------------------------------------------
# Launch overhead
# ---------------------------------------------------------------------------------------
if HAS_TRITON:

    @triton.jit
    def _noop(X):
        pass


def launch_overhead(device: str, iters: int = 1000) -> list[dict]:
    rows = []
    x = torch.empty(1, device=device)
    if HAS_TRITON:
        for _ in range(50):
            _noop[(1,)](x)
        torch.cuda.synchronize()
        s = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            s[i].record(); _noop[(1,)](x); e[i].record()
        torch.cuda.synchronize()
        ts = sorted(a.elapsed_time(b) for a, b in zip(s, e))
        rows.append(dict(op="launch_floor", impl="triton_noop", median_ms=statistics.median(ts),
                         p5_ms=ts[int(0.05 * iters)], p95_ms=ts[int(0.95 * iters)]))
    return rows


# ---------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------
def op_uses_case(op: str, case: Case) -> bool:
    """RMSNorm ignores layout/OTF, so run it once instead of once per RoPE variant."""
    return op.startswith(("rope", "fused")) or (case.layout == "interleaved"
                                                and not case.on_the_fly)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ops", nargs="*", default=OPS, choices=OPS)
    ap.add_argument("--dtypes", nargs="*", default=list(DTYPES), choices=list(DTYPES))
    ap.add_argument("--impls", nargs="*", default=IMPLS, choices=IMPLS)
    ap.add_argument("--layouts", nargs="*", default=["interleaved", "split_half"],
                    choices=["interleaved", "split_half"])
    ap.add_argument("--warmup", type=int, default=25)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--quick", action="store_true", help="100 iters + no inductor")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--config-sweep", action="store_true")
    ap.add_argument("--d-sweep", action="store_true", help="add the head-dim sweep")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the planned cases and modelled traffic, no CUDA needed")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    iters = 100 if args.quick else args.iters
    impls = [i for i in args.impls if not (args.quick and i == "inductor")]
    if args.no_compile:
        impls = [i for i in impls if i != "inductor"]

    shapes = list(SHAPES)
    if args.d_sweep:
        shapes += [("d-sweep", s) for s in D_SWEEP]

    cases = []
    has_rope = any(o.startswith(("rope", "fused")) for o in args.ops)
    layouts = args.layouts if has_rope else ["interleaved"]
    cos_modes = [False, True] if has_rope else [False]
    for regime, shape in shapes:
        for dtype_name in args.dtypes:
            for layout in layouts:
                for otf in cos_modes:
                    cases.append(Case(regime, shape, DTYPES[dtype_name], layout, otf))

    if args.dry_run:
        cells = sum(1 for case in cases for op in args.ops if op_uses_case(op, case))
        print(f"dry run: {len(cases)} case(s), {cells} op/case cell(s), "
              f"{cells * len(impls)} timed cells")
        total = 0
        for case in cases:
            b, t, h, d = case.shape
            for op in args.ops:
                if op_uses_case(op, case):
                    total += traffic_bytes(op, b, t, h, d, case.dtype.itemsize,
                                           case.on_the_fly)
        print(f"modelled traffic for one call of every op/case: {total/2**30:.2f} GiB")
        print("sample (fused fwd / fused fwd+bwd):")
        for shape in ((1, 1, 16, 2048), (8, 512, 16, 2048)):
            b, t, h, d = shape
            f = traffic_bytes("fused_fwd", b, t, h, d, 2, False)
            fb = traffic_bytes("fused_fwd_bwd", b, t, h, d, 2, False)
            print(f"  {shape}: {f:>13,d} B / {fb:>15,d} B")
        return

    if not torch.cuda.is_available():
        raise SystemExit(
            "No CUDA device. This script intentionally refuses to emit timing numbers on "
            "CPU: they would not be HBM measurements. Run it on a GPU host "
            "(see scripts/remote.sh). For correctness on CPU use TRITON_INTERPRET=1 make test. "
            "Use --dry-run to validate the case matrix without a GPU."
        )
    device = args.device
    torch.cuda.set_device(device)
    name = torch.cuda.get_device_name(device)
    key, spec = pick_gpu(name)
    args.out.mkdir(parents=True, exist_ok=True)

    print(f"GPU: {name} ({key})  peak BW {spec['bw']/1e9:.0f} GB/s")
    print(f"warmup={args.warmup} iters={iters} impls={impls}")
    rows: list[dict] = []
    sweep_rows: list[dict] = []

    if args.config_sweep:
        print("\n== config sweep ==")
        for dtype_name in args.dtypes:
            sweep = config_sweep(device, DTYPES[dtype_name], (512, 2048, 8192), iters)
            for r in sweep:
                r["dtype"] = dtype_name
                r["gpu"] = key
                sweep_rows.append(r)

    for ci, case in enumerate(cases):
        tensors = make_tensors(case, device)
        for op in args.ops:
            if not op_uses_case(op, case):
                continue
            for impl in impls:
                if impl == "native":
                    # There is no native single-call RoPE, so the "native" baseline only
                    # exists for RMSNorm and for the fused op (ATen RMSNorm + eager RoPE).
                    if op.startswith("rope") or not HAS_NATIVE_RMS:
                        continue
                runner = Runner(op, impl, tensors)
                # Compile / allocate once outside the timed region.
                try:
                    runner.run()
                    torch.cuda.synchronize()
                except Exception as exc:
                    print(f"  SKIP {op} {impl} {case.name} {case.dtype}: {exc}",
                          file=sys.stderr)
                    continue
                try:
                    res = time_runner(runner, args.warmup, iters)
                except Exception as exc:
                    print(f"  FAIL {op} {impl} {case.name} {case.dtype}: {exc}",
                          file=sys.stderr)
                    continue
                b, t_, h, d = case.shape
                nbytes = traffic_bytes(op, b, t_, h, d, tensors["x"].element_size(),
                                       case.on_the_fly)
                nflops = flops_per_elem(op) * b * t_ * h * d
                gbps = nbytes / (res["median_ms"] * 1e-3) / 1e9
                tflops = nflops / (res["median_ms"] * 1e-3) / 1e12
                row = dict(
                    gpu=key, device_name=name, regime=case.regime,
                    op=op, impl=impl, layout=case.layout if op.startswith(("rope", "fused")) else "-",
                    on_the_fly=int(case.on_the_fly and op.startswith(("rope", "fused"))),
                    dtype=str(case.dtype).replace("torch.", ""),
                    B=b, T=t_, H=h, D=d,
                    median_ms=res["median_ms"], p5_ms=res["p5_ms"], p95_ms=res["p95_ms"],
                    bytes=nbytes, gbps=gbps, pct_peak=100.0 * gbps / (spec["bw"] / 1e9),
                    tflops=tflops, intensity=nflops / nbytes,
                    peak_frac=100.0 * tflops / (peak_for(spec, case.dtype) / 1e12),
                )
                rows.append(row)
                print(f"[{ci+1}/{len(cases)}] {op:18s} {impl:8s} {case.name:24s} "
                      f"{str(case.dtype):16s} {case.layout:11s} otf={int(case.on_the_fly)} "
                      f"{res['median_ms']*1e3:9.2f} us  {gbps:8.1f} GB/s "
                      f"({row['pct_peak']:5.1f}% peak)  p5/p95="
                      f"{res['p5_ms']*1e3:.1f}/{res['p95_ms']*1e3:.1f} us")

    # Launch floor rows
    for r in launch_overhead(device):
        rows.append(dict(gpu=key, device_name=name, regime="launch", op=r["op"],
                         impl=r["impl"], layout="-", on_the_fly=0, dtype="-",
                         B=1, T=1, H=1, D=1, median_ms=r["median_ms"],
                         p5_ms=r["p5_ms"], p95_ms=r["p95_ms"], bytes=0, gbps=0.0,
                         pct_peak=0.0, tflops=0.0, intensity=0.0, peak_frac=0.0))

    # Speedups, keyed on the exact (op, dtype, shape, layout, otf) case.
    groups: dict[tuple, dict[str, float]] = {}
    for r in rows:
        if r["op"] in ("launch_floor", "rmsnorm_fwd_config"):
            continue
        k = (r["op"], r["dtype"], r["B"], r["T"], r["H"], r["D"], r["layout"], r["on_the_fly"])
        groups.setdefault(k, {})[r["impl"]] = r["median_ms"]
    for r in rows:
        k = (r["op"], r["dtype"], r["B"], r["T"], r["H"], r["D"], r["layout"], r["on_the_fly"])
        med = groups.get(k, {})
        base = med.get("triton")
        for impl in ("native", "eager", "inductor"):
            r[f"speedup_vs_{impl}"] = (med[impl] / base) if base and impl in med else None

    csv_path = args.out / f"bench_{key.replace(' ', '_')}.csv"
    fields = list(rows[0].keys()) if rows else []
    with csv_path.open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)

    meta = dict(
        gpu=name, key=key, spec=spec, torch=torch.__version__,
        triton=triton.__version__ if HAS_TRITON else None,
        cuda=torch.version.cuda, warmup=args.warmup, iters=iters,
        impls=impls, argv=sys.argv, timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
        notes="Peak constants are spec-sheet values; measured numbers are in the CSV.",
    )
    json_path = args.out / f"bench_{key.replace(' ', '_')}.json"
    json_path.write_text(json.dumps(meta, indent=2))
    print(f"\nwrote {csv_path}\nwrote {json_path} ({len(rows)} rows)")

    if sweep_rows:
        sweep_path = args.out / f"config_sweep_{key.replace(' ', '_')}.csv"
        with sweep_path.open("w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(sweep_rows[0]))
            wr.writeheader()
            wr.writerows(sweep_rows)
        print(f"wrote {sweep_path} ({len(sweep_rows)} rows)")


if __name__ == "__main__":
    main()
