# rmsnorm-rope-triton

[![tests](https://github.com/ajaybe-ops/rmsnorm-rope-triton/actions/workflows/tests.yml/badge.svg)](https://github.com/ajaybe-ops/rmsnorm-rope-triton/actions/workflows/tests.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![python 3.12](https://img.shields.io/badge/python-3.12-3776ab.svg)](.github/workflows/tests.yml)

Triton implementations of **RMSNorm**, **RoPE** (both layouts), and a **fused
RMSNorm → RoPE** kernel, each with a hand-written analytic backward and a
`torch.autograd.Function` wrapper.

The CI workflow runs the real `@triton.jit` kernels through Triton's CPU interpreter on
every push, so the numerical claims are re-checked on a machine with no GPU.

The project was built and validated on a machine with **no NVIDIA GPU**. That fact
shapes this README: numerics and code generation are real, measured results; throughput
and profiler counters are not, and are never invented. Section
[“What is measured”](#what-is-measured) separates the two.

## Status

| Area | Status | Evidence |
|---|---|---|
| Forward/backward numerics | **Verified** | 145 pytest checks vs float64 reference; `benchmarks/results/parity.csv` |
| Analytic gradients | **Verified** | `torch.autograd.gradcheck` in float64, both layouts, table + on-the-fly |
| Actual Triton codegen | **Verified** | 243 kernel/config/arch compiles; `ptxas` registers, shared memory, occupancy, and PTX load/store width |
| GPU latency / achieved BW / speedups | **Not measured** | no CUDA device in the build environment |
| `ncu` / `nsys` counters | **Not measured** | scripts provided; no device to capture on |
| Two-GPU comparison | **Not measured** | same; results are keyed per GPU when you run it |

## Layout

```
kernels/
  rmsnorm.py      RMSNorm fwd + analytic dx/dw (no atomics)
  rope.py         RoPE fwd/bwd, interleaved + split-half, table + on-the-fly
  fused.py        RMSNorm -> RoPE fwd/bwd, no materialised intermediate
  reference.py    float64 references, eager baselines, tolerances
  _utils.py       dtype policy, block/warp heuristics, interpreter detection
tests/
  conftest.py             selects CUDA or TRITON_INTERPRET=1
  test_correctness.py     shapes, dtypes, eps, zeros, offsets, determinism, parity
  test_gradcheck.py       float64 gradcheck + fp32 finite differences
benchmarks/
  bench.py          CUDA-event sweep: Triton / ATen / eager / torch.compile
  static_compile.py offline triton.compile + ptxas occupancy table
  roofline.py       model plot + measured points, from committed CSVs only
  profile_one.py    one-op driver for ncu / nsys
  results/          CSVs (see results/README.md)
plots/
  roofline_model.png    analytic roofline, explicitly “no measured points”
  static_occupancy.png  ptxas-derived registers and occupancy
scripts/
  remote.sh   bootstrap a rented GPU box
  profile.sh  ncu reports, side by side with ATen
  nsys.sh     decode launch-gap timeline
```

## Quick start

On a CUDA host (Linux, driver ≥ 550):

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
make test
make bench
```

`make test` runs the real `@triton.jit` kernels through Triton's CPU interpreter in
18.6 s on an idle machine and ~50 s when the build machine is loaded (145 tests, both
under the 60 s budget), and faster on a GPU. `make bench` **refuses to run without CUDA**
rather than emitting misleading CPU timings.

For a CPU-only checkout on Windows, the only extra step is the unofficial Triton wheel:

```powershell
pip install torch==2.9.1 triton-windows==3.5.1.post24 pytest matplotlib
python -m pytest -q tests        # conftest sets TRITON_INTERPRET=1 automatically
```

## API

```python
import torch
from kernels import build_rope_tables, fused_rmsnorm_rope, rmsnorm, rope

x = torch.randn(2, 16, 8, 2048, device="cuda", dtype=torch.bfloat16)
w = torch.randn(2048, device="cuda", dtype=torch.bfloat16)
cos, sin = build_rope_tables(T=16, head_dim=2048, device="cuda")

y  = rmsnorm(x, w, eps=1e-6)
r  = rope(x, cos, sin, layout="split_half")          # or "interleaved"
z  = fused_rmsnorm_rope(x, w, cos, sin, layout="split_half")

# KV-cache decode: positions may start at any offset, table may be longer than T
pos = torch.arange(1000, 1016, device="cuda")
r2 = rope(x, cos_long, sin_long, layout="split_half", positions=pos)

# on-the-fly cos/sin: no table read, two SFU ops per pair
r3 = rope(x, layout="split_half", on_the_fly=True)
z3 = fused_rmsnorm_rope(x, w, layout="split_half", on_the_fly=True)
```

All ops accept `(B, T, H, D)` and `(T, H, D)`; `D` need not be a power of two (RoPE
requires even `D`). `positions` accepts `(T,)` or `(B, T)`. Tables accept the HF-style
duplicated `(L, D)` shape and use the first half.

## Correctness

The reference does the arithmetic in **float64** and only then rounds to the input dtype,
so an fp32 tolerance compares the kernel to the true answer, not to another fp32
rounding. Every assertion is `torch.testing.assert_close`; low-precision runs additionally
must satisfy an absolute 2-ULP-at-max-magnitude bound.

Measured through `TRITON_INTERPRET=1` on CPU (actual `@triton.jit` kernels, not the
PyTorch fallback), shape `(2, 5, 2, 128)`, default interleaved layout:

| op | dtype | max abs | max rel | max rel, \|ref\| > 1e-3·max | ULP at max magnitude |
|---|---|---|---|---|---|
| RMSNorm | fp32 | 4.77e-07 | 1.99e-07 | 1.99e-07 | 0.57 |
| RoPE | fp32 | 2.38e-07 | 5.29e-06 | 1.89e-06 | 0.54 |
| fused | fp32 | 9.54e-07 | 1.03e-05 | 2.19e-06 | 1.15 |
| RMSNorm | bf16 | 3.13e-02 | 7.75e-03 | 7.75e-03 | 0.57 |
| RoPE | bf16 | 1.56e-02 | 7.75e-03 | 7.75e-03 | 0.54 |
| fused | bf16 | 3.13e-02 | 1.97e+00 | 1.42e-01 | 0.57 |
| RMSNorm | fp16 | 0.0 | 0.0 | 0.0 | 0.00 |
| RoPE | fp16 | 0.0 | 0.0 | 0.0 | 0.00 |
| fused | fp16 | 3.91e-03 | 5.02e-02 | 1.39e-02 | 0.57 |

The fused-bf16 `max rel = 1.97` is a near-zero cancellation artifact (the output crossed
zero); its absolute error is 2^-5 and its error at the largest magnitude is 0.57 ULP.
That is why the table reports absolute error and ULP-at-max next to relative error
instead of hiding behind one number. Raw data: `benchmarks/results/parity.csv`.

Coverage:

- `D ∈ {64, 96, 128, 160, 256, 512, 1024, 2048}` plus `D = 100`; ragged `T`;
  `B=1,T=1` single token; all-zero input; `eps ∈ {0, 1e-8, 1e-2}`.
- fp32, bf16, fp16; both RoPE layouts; precomputed table and on-the-fly cos/sin.
- Non-zero position offsets (KV-cache decode) and HF-duplicated tables.
- Determinism: forward and backward run repeatedly and compared with `torch.equal`
  (bit-exact), on the same process/device.
- `torch.autograd.gradcheck` in float64 (RMSNorm, RoPE ×2 layouts, fused ×2 layouts ×
  table/OTF), plus central finite differences in fp32 on the fused path.

The spec's correctness section names a single `test_kernels.py`; the deliverable layout
splits that into `tests/test_correctness.py` (shapes, dtypes, parity, determinism) and
`tests/test_gradcheck.py` (float64 gradcheck + fp32 finite differences). Both run under
`make test`, and the split is the one the layout asks for.

## What is measured

**Static compiler data** (`benchmarks/results/static_compile.csv`) is real: every row is
a `triton.compile` for `sm_80` / `sm_89` / `sm_90`, followed by `ptxas -v` reporting
registers, spill bytes and shared-memory bytes; the widest global load/store is parsed
from the generated PTX. The compile mirrors the JIT's alignment specialisation (pointer
arguments and `D` marked 16-byte aligned), because without it the compiler cannot prove
the row stride is aligned and emits 16-bit scalar accesses that never run. Occupancy is
then derived from the documented per-SM limits. **239 of the 243 rows spill nothing**;
the other four are the A100 RoPE kernels with on-the-fly cos/sin at 8 warps, which spill
8 B of stores and 8 B of loads each. Selected rows at `D=2048`, bf16:

| arch | kernel | layout / cos-sin | warps | BLOCK | regs | shared | ld/st bits | occupancy |
|---|---|---|---|---|---|---|---|---|
| A100 | RMSNorm fwd | row | 8 | 2048 | 26 | 32 B | 128/128 | 100% |
| A100 | RMSNorm bwd_dx | row | 8 | 2048 | 32 | 32 B | 128/128 | 100% |
| A100 | RoPE fwd | split / table | 8 | 1024 | 24 | 0 B | 128/64 | 100% |
| A100 | RoPE fwd | interleaved / OTF | 8 | 1024 | 32 | 0 B | 128/128 | 100% (16 B spill) |
| A100 | fused fwd | split / table | 8 | 1024 | 31 | 32 B | 128/64 | 100% |
| A100 | fused fwd | interleaved / OTF | 8 | 1024 | 45 | 32 B | 128/128 | 62.5% |
| H100 | fused fwd | split / table | 8 | 1024 | 32 | 32 B | 128/64 | 100% |
| H100 | fused fwd | interleaved / OTF | 8 | 1024 | 45 | 32 B | 128/128 | 62.5% |
| 4090 | fused fwd | interleaved / OTF | 8 | 1024 | 45 | 32 B | 128/128 | 83.3% |

RMSNorm also appears with `BLOCK=1024` at `D=2048` in the config sweep (20 registers,
64-bit accesses); the row quoted above is the heuristic `BLOCK=D` variant. The `BLOCK`
column exists so the two are not confused.

Vector width follows elements-per-thread. When a thread owns 8 or more bf16 values the
loads and stores are `ld/st.global.v4.b32` (128-bit); at 4 values they are 64-bit, and at
one value 16-bit. So `D=2048` at 8 warps with the default `BLOCK=D` is 128-bit; forcing
`BLOCK=1024` halves it to 64-bit. `D=1024` at 8 warps is 64-bit and `D=128` is `64/16b` —
the 16-bit store is expected, not a regression. Stores are 128-bit when the kernel writes
the whole row in one statement (interleaved) and 64-bit when it writes the two halves
separately (split-half).

| Roofline (model only, no measured points) | ptxas registers / occupancy |
|---|---|
| ![Roofline model for RMSNorm, RoPE and fused RMSNorm -> RoPE on A100, H100 and RTX 4090](plots/roofline_model.png) | ![Registers and occupancy from ptxas for A100, H100 and RTX 4090](plots/static_occupancy.png) |

Both figures are generated from committed data by `python benchmarks/roofline.py`. The
roofline never shows a measured point unless a `bench_<GPU>.csv` exists.

**Analytic** arithmetic intensity, bf16 (derivation in `ANALYSIS.md`):

| op | FLOPs/element | bytes/element | AI (FLOP/B) | bound |
|---|---|---|---|---|
| RMSNorm fwd | 4 | 4 | 1.0 | memory |
| RMSNorm fwd+bwd | 14 | 14 | 1.0 | memory |
| RoPE fwd | 3 | 4 | 0.75 | memory |
| RoPE fwd+bwd | 6 | 8 | 0.75 | memory |
| fused fwd | 7 | 4 | 1.75 | memory |
| fused fwd+bwd | 20 | 14 | 1.43 | memory |

The ridge point is 164–403 FLOP/B on the cards in scope, so every kernel here is
memory-bound by an order of magnitude. Peak-bandwidth lower bounds for the fused forward
(no launch overhead, no measured numbers):

| shape | H100 (3.35 TB/s) | A100 (1.555 TB/s) | 4090 (1.008 TB/s) |
|---|---|---|---|
| decode `1×1×16×2048` | 45 ns | 98 ns | 150 ns |
| prefill `8×512×16×2048` | 163 µs | 351 µs | 541 µs |

At decode shapes the entire memory work is **~0.045–0.15 µs**, while an empty kernel
launch is a few microseconds. Decode is launch-bound; fusion helps there by reducing
the number of launches, not by moving fewer bytes.

## What is *not* measured

There is no CUDA device in this environment (`torch 2.9.1+cpu`, Intel integrated
graphics). Therefore this repo contains **no measured latency, achieved bandwidth,
speedup, `ncu` counter, or `nsys` timeline**. `benchmarks/results/bench_*.csv` is
absent by design; `make bench` exits with an error on CPU. Any performance claim in a
review of this repo should be treated as a prediction until `make bench` is run on a GPU.

Expected behavior, stated as ceilings rather than results:

- Fusion removes the intermediate: forward traffic is `4·N·s` bytes separate vs
  `2·N·s` fused, so the **forward traffic ceiling is 2×**. For fwd+bwd the separate
  pipeline is `11·N·s` vs `7·N·s`, a **1.57× ceiling** (the backward `dw` kernel
  re-reads `x` and `dy` in both implementations).
- Against ATen `F.rms_norm` the forward is already one fused kernel; expect parity, not
  a large win. Against eager PyTorch the win comes from removing materialized
  intermediates. Against `torch.compile` the honest expectation is parity on
  RMSNorm; the fused kernel can win where Inductor leaves RoPE as a second kernel.
- `dw` costs a separate reduction kernel. It is negligible in prefill and a visible
  extra launch in decode.

## Definition of done (spec §7)

| # | Requirement | State | Where |
|---|---|---|---|
| 1 | `make test` < 60 s, float64 `gradcheck` passes | **done** | 145 tests; 18.6 s idle / ~50 s under load on the CPU interpreter; `tests/test_gradcheck.py` |
| 2 | fp32 parity atol 1e-5; bf16/fp16 max error reported numerically | **done** | table above; `benchmarks/results/parity.csv` |
| 3 | Beat native PyTorch and beat/match `torch.compile` | **blocked: no GPU** | protocol in `bench.py`; ceilings in “What is *not* measured” |
| 4 | Achieved BW ≥ 70% of peak, roofline plot proving it | **blocked: no GPU** | `plots/roofline_model.png` is the model only; `bench.py` computes achieved BW and `% peak` when run |
| 5 | `ANALYSIS.md`: intensity, ridge point, traffic, occupancy, fusion trade-off | **done** | `ANALYSIS.md` §§1–5, numbers from `static_compile.csv` |
| 6 | `ncu` report committed and named in README | **blocked: no GPU** | `scripts/profile.sh`; expected artifacts listed in `benchmarks/results/ncu/README.md` |
| 7 | Fused RMSNorm+RoPE shipped (or gated with data) | **done** | `kernels/fused.py`, both layouts, table + on-the-fly, `layout=` and `on_the_fly=` flags |
| 8 | README reproduces in exactly 3 commands on a fresh machine | **done (CUDA host)** | venv+pip, `make test`, `make bench` |
| 9 | “What surprised me” paragraph with a contradicting measurement | **done** | section below; items 1–4 |

Items 3, 4 and 6 are the only ones that cannot be turned green in this environment.
They need a GPU; the code path that produces each one is present and is the same code
path exercised here on CPU. Item 8 is verified for its first two commands on this
checkout; its third command is `make bench`, i.e. the blocked GPU path.

### Hardware plan for the missing measurements

| Tier | Card | Peak HBM | `arch` used by `static_compile.py` |
|---|---|---|---|
| datacenter | H100 SXM (or A100 80 GB) | 3.35 TB/s (1.555 TB/s) | 90 (80) |
| consumer / edge | RTX 4090 (or L4 if only a 70 W slot is available) | 1.008 TB/s (0.300 TB/s) | 89 |

Two tiers are enough to show the memory-bound regime is bandwidth-proportional rather
than a property of one card. `bench.py` keys its CSV on the device name, so the same
command on both hosts produces `bench_H100.csv` and `bench_RTX4090.csv`, and
`roofline.py` plots them against their own ridge points. No cloud credentials or remote
hosts are configured in this environment, which is why neither CSV exists here.

## Determinism and atomics

There are **no atomics** anywhere. `dw` is accumulated into `ceil(rows/128)` row-split
partials and reduced with `torch.sum` (a deterministic tree). Forward and backward
outputs are bit-identical across repeated calls in the same process/device; the test
suite asserts this with `torch.equal`. Cross-architecture and cross-torch-version
bit-reproducibility is not claimed.

## Benchmark protocol

`benchmarks/bench.py` is deliberately strict:

- `torch.cuda.Event` per iteration, `synchronize()` around the timed region, 25 warmup
  iterations, 200 measured (100 with `--quick`).
- Reports median, p5 and p95, never a single min.
- Baselines: ATen `F.rms_norm`, eager composition, and `torch.compile` (Inductor).
- Shapes cover decode and prefill, `D ∈ {64…2048}` with `--d-sweep`, and all three
  dtypes. Results are written per GPU (`bench_<GPU>.csv`), so a two-GPU run is simply
  the same command on both hosts; `roofline.py` plots each keyed GPU separately.
- Speedups are computed per exact `(op, dtype, shape, layout, cos-sin mode)` case and
  stored next to the timings. No geometric mean across dissimilar shapes.

## Reproduce on a GPU

```bash
scp -r rmsnorm-rope-triton root@<host>:/workspace/
ssh root@<host> 'cd /workspace/rmsnorm-rope-triton && bash scripts/remote.sh'
```

`remote.sh` checks the driver, installs CUDA PyTorch + Triton, runs `make test`,
`make static`, `make bench`, and `ncu` if available. For two GPUs, run the same script
on the second host; the CSVs and plots are keyed by device name and can be merged by
copying them into `benchmarks/results/`.

Profiler evidence:

```bash
make profile   # ncu: Triton vs ATen RMSNorm, RoPE, fused; writes .ncu-rep + .txt
make nsys      # decode B=1,T=1 launch-gap timeline
```

## A bug the tests caught

The fused `dw` kernel originally stored the two split-half accumulators at
`split*D + 2*i` and `split*D + 2*i + 1` — correct for the interleaved layout, but for
`split_half` it interleaved two halves that should have been stored at `i` and
`HALF+i`. The forward and `dx` were right, so a forward-only smoke test passed. The
float64 `gradcheck` failed on `w`, which localized it to `dw`. It is now covered by
`test_fused_backward` for both layouts and by the independent fp32 finite-difference
check.

## What surprised me

1. **My first static table was wrong, and the PTX proved it.** Without the JIT's alignment
   specialisation (`tt.divisibility` on pointers and on `D`), Triton cannot prove the row
   stride is 16-byte aligned, so it emitted scalar `st.global.b16` stores and 4096 B of
   shared memory for the interleaved path. With the same hints the JIT applies at launch,
   the store is `st.global.v4.b32` (128-bit) and shared memory is 0 B. The
   “interleaved costs 4 KiB” conclusion I had already written was an artifact of a
   compile that never runs. The CSV now records `ld_bits`/`st_bits`, so the claim is
   checkable instead of narrative.
2. **A 16-warp CTA is a register cliff on the 4090, but only at `D=8192`.** At 52
   registers, 512 threads need `52·512 = 26,624` registers, so only two blocks fit in
   64K, and `2·512/1536 = 66.7%` occupancy. At `D=2048` the same kernel is 24 registers
   and reaches 100%. The boundary is `3·512·R ≤ 65536`, i.e. `R ≤ 42` for three blocks;
   above that, 16 warps is worse than 8 on this card.
3. **Relative error is the wrong single number for fused bf16.** The fused output
   crosses zero, so `max rel` hits 1.97 while absolute error is 2^-5 and ULP-at-max is
   0.57. A kernel could “fail” a relative-error gate while being correctly rounded.
4. **Deterministic `dw` changes the schedule, not just the numbers.** Avoiding atomics
   forces a partial matrix and a second reduction; that is cheap in prefill but is one
   more launch in decode, exactly where launch overhead dominates.

## Limitations

- All numerical validation here ran through Triton's CPU interpreter. It executes the
  real kernel IR semantics and the real autograd wrappers, but it does not exercise GPU
  instruction selection, `cp.async`, or actual bf16 tensor-core behavior. The fp32,
  bf16 and fp16 error numbers should be re-confirmed with `make test` on the target GPU.
- `D > 8192` is supported by the looping kernels but is outside the compiled sweep.
- The `dw` reduction is deterministic but not the fastest possible; a cooperative
  reduction or atomics would be faster and non-deterministic.
- No multi-GPU or distributed measurements exist.
