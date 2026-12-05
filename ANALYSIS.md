# Analysis: cost model, roofline, occupancy, and what would falsify it

This document derives the numbers the repo is built around. It separates three kinds of
statement:

- **Verified here**: numerics, `gradcheck`, and `ptxas` resource data. Reproducible on
  the machine that produced this checkout.
- **Derived**: arithmetic intensity, byte counts, occupancy formulas, lower bounds. The
  arithmetic is shown so it can be checked by hand.
- **Predicted / unmeasured**: latency, achieved bandwidth, speedups, profiler counters.
  There is no CUDA device in the build environment, so none of these appear as results.

The central conclusion is simple and does not depend on a GPU measurement: every kernel
here has arithmetic intensity below **2.0 FLOP/byte**, while the roofline ridge point on
the target cards is **164–403 FLOP/byte**. These ops are memory-bound by roughly two
orders of magnitude. Optimisation is therefore about bytes moved and launches issued,
not FLOPs.

---

## 1. Cost model

### 1.1 Symbols

| symbol | meaning |
|---|---|
| `B, T, H, D` | batch, sequence, heads, head dim |
| `N = B·T·H·D` | number of elements |
| `R = B·T·H` | number of rows |
| `s` | bytes per element (2 for bf16/fp16, 4 for fp32) |
| `otf` | on-the-fly cos/sin (no table read) |

### 1.2 FLOPs per element

Counted as FMA-equivalent scalar operations, with `rsqrt`/`eps` amortised. The exact
count is unimportant at AI ≈ 1; it is stated so the ratio is auditable.

**RMSNorm.** Forward computes `rstd = (mean(x²)+eps)^(-1/2)` and `y = x·rstd·w`:
square + reduction add (2), scale by `rstd` (1), scale by `w` (1) → **4**.

Backward, with `g = mean(dy·w·x)`:
`dx = rstd·(dy·w − rstd²·x·g)` and `dw = Σ_rows dy·x·rstd`.
`g` costs 2, `dx` costs 6 (two products, one subtract, one scale, plus the `rstd²`
factor), `dw` costs 2 → **10** for the backward, **14** for fwd+bwd.

**RoPE.** Each output pair is `(x0·c − x1·s, x0·s + x1·c)`: 2 multiplies + 1 add per
output element → **3** forward, **3** backward (the transpose rotation has the same
count).

**Fused RMSNorm → RoPE.** Forward = 4 + 3 = **7**. Backward = rotation 3 + `dn·w` 2 +
`g` 2 + `dx` 4 + `dw` 2 = **13**, so fwd+bwd = **20**.

These counts exclude `cos`/`sin` generation and the `dw` reduction, which are accounted
for in bytes and launch analysis instead.

### 1.3 Bytes per element

Asymptotic activation traffic, bf16, excluding the table/weight/rstd terms:

| op | reads | writes | bytes/element |
|---|---|---|---|
| RMSNorm fwd | `x` | `y` | 4 |
| RMSNorm fwd+bwd | `x, dy` (fwd, dx, dw) | `y, dx` | 14 |
| RoPE fwd | `x` | `y` | 4 |
| RoPE fwd+bwd | `x, dy` | `y, dx` | 8 |
| fused fwd | `x` | `y` | 4 |
| fused fwd+bwd | `x, dy` (fwd, dx, dw) | `y, dx` | 14 |

The backward counts are the actual traffic of this implementation: it saves `rstd`
(4 bytes per row), **not** the normalised activation. The `dx` kernel reads `x` and `dy`
to form `dx`; the separate deterministic `dw` kernel then **re-reads `x` and `dy`**.
That is why a training step is 7 activation passes (`2` forward + `3` dx + `2` dw), not
5. Skipping the second read would require fusing `dw` into `dx` with atomics or a
cooperative reduction; §4 explains why that trade was not taken.

### 1.4 Arithmetic intensity and ridge point

`AI = FLOPs / bytes`:

| op | bf16 AI | fp32 AI |
|---|---|---|
| RMSNorm fwd | 1.00 | 0.50 |
| RMSNorm fwd+bwd | 1.00 | 0.50 |
| RoPE fwd | 0.75 | 0.375 |
| RoPE fwd+bwd | 0.75 | 0.375 |
| fused fwd | 1.75 | 0.875 |
| fused fwd+bwd | 1.43 | 0.714 |

Ridge point `AI* = peak FLOP/s / peak BW` (spec-sheet peaks, used only for
normalisation):

| GPU | bf16 peak | BW | ridge bf16 | ridge fp32 |
|---|---|---|---|---|
| A100 | 312 TFLOP/s | 1555 GB/s | 200.6 FLOP/B | 12.5 |
| H100 | 989 TFLOP/s | 3350 GB/s | 295.2 FLOP/B | 20.0 |
| RTX 4090 | 165.2 TFLOP/s | 1008 GB/s | 163.9 FLOP/B | 81.9 |
| L4 | 121 TFLOP/s | 300 GB/s | 403.3 FLOP/B | 101.0 |
| T4 | 65 TFLOP/s | 320 GB/s | 203.1 FLOP/B | 25.3 |

All operating points are at `AI ≤ 2`, at least **80×** left of the nearest ridge. The
attainable performance is `AI · BW`, i.e. roughly 2.5–6 TFLOP/s on H100 even at 100% of
peak BW — the tensor cores are irrelevant for these kernels. This is why the kernel
design is a streaming design: one row per program, vectorised contiguous loads, no
tiling for reuse.

### 1.5 Roofline figure

`plots/roofline_model.png` shows the bf16 and fp32 rooflines for A100, H100 and 4090,
the ridge point, and green ticks at the derived intensities. The title and annotation
state that it contains **no measured points**. `benchmarks/roofline.py` only adds
measured points when a `bench_<GPU>.csv` exists; it never invents them.

---

## 2. Memory-traffic accounting

The per-element table is the asymptotic part. Full per-call traffic, including the
terms that dominate small shapes, is:

```
RMS fwd       = 2·N·s + 4·R + D·s
RMS bwd       = 5·N·s + 8·R + D·s + dw        # dx (3·N·s) + dw reads (2·N·s)
RMS fwd+bwd   = 7·N·s + 12·R + 2·D·s + dw
RoPE fwd      = 2·N·s + Ttab
RoPE bwd      = 2·N·s + Ttab
Fused fwd     = 2·N·s + 4·R + D·s + Ttab
Fused bwd     = 5·N·s + 8·R + D·s + 2·Ttab + dw
Fused fwd+bwd = 7·N·s + 12·R + 2·D·s + 3·Ttab + dw
dw            = 2·splits·D·4 + 4·D

Ttab = (1−otf)·4·T·D  +  otf·2·D  +  8·B·T
```

Justification for each term:

- `4·R` is the saved `rstd` (fp32 per row), written once in forward. The `dx` and `dw`
  kernels each read it, so a training step accounts `12·R` reads/writes.
- `D·s` is the weight vector. The forward and the `dx` kernel read it, so training
  accounts `2·D·s`; it is not counted per row because it is L1/L2 resident.
- `Ttab` uses the fact that a `(T, D/2)` fp32 cos and sin table is `4·T·D` bytes. It is
  assumed to stay hot in L2 across the `H` heads, so its HBM cost is one pass per
  kernel, not `H` passes. The fused backward runs `dx` and `dw`, hence `2·Ttab` there
  and `3·Ttab` for fwd+bwd. With `otf`, the kernel instead reads `inv_freq` (`D/2`
  floats = `2·D` bytes) once per launch, also assumed cached.
- `8·B·T` is the int64 position vector, read once per launch.
- `splits = ceil(R / min(128, next_pow2(R)))`. The `dw` kernel writes `splits·D`
  fp32 partials; `torch.sum` reads them and writes `D` floats. That is
  `2·splits·D·4 + 4·D` bytes.
- Write-allocate is not modelled: on NVIDIA, global stores that fully cover a 32-byte
  sector do not need to read the line. The row-contiguous stores here satisfy that.

### 2.1 Why fusion: the 2× forward and 1.57× training ceilings

Separate forward reads `x` and writes the normalised tensor (`2·N·s`), then RoPE reads
that tensor and writes `y` (`2·N·s`): **4·N·s**. The fused kernel reads `x` once and
writes `y` once: **2·N·s**. Ceiling: **2×** less activation traffic.

Separate training (forward + backward of both ops) is `7·N·s + 4·N·s = 11·N·s`; fused is
`7·N·s`. Ceiling: **1.57×**. These are traffic ratios, not measured speedups. Real
speedups are lower because of launch overhead, imperfect overlap, and the table/`dw`
terms. Note that most of the training gap disappears if the baseline can reuse the
`dw` kernel's reads (e.g. a fused `dx`+`dw` kernel), which this implementation does not
do for determinism reasons.

### 2.2 Table vs on-the-fly cos/sin

The table's share of forward traffic is

```
4·T·D / (2·N·s) = 2 / (B·H·s)
```

independent of `T` and `D`. For bf16 (`s=2`):

| B·H | table share of forward traffic |
|---|---|
| 16 (decode, 1×16) | 6.25% |
| 128 | 0.78% |
| 4096 (8×512×16 prefill) | 0.024% |

So at prefill the table is noise; at decode it is a measurable 6% of a very small
number. On-the-fly removes that 6% at the cost of `cos`+`sin` per pair. Counting one
SFU op per element and ~4.2e12 SFU ops/s on H100, the prefill cost is ~32 µs against
~160 µs of HBM time: hidden, but not free. It also raises register pressure — fused
`31 → 45`, RoPE `26 → 32` on A100 — which drops fused occupancy from 100% to 62.5%
(see §3). This is a genuine trade, not a clear winner; the benchmark has an `on_the_fly`
axis precisely to measure it.

### 2.3 `dw` determinism traffic

`splits` is `ceil(R/128)` for large `R`. At prefill (`R = 65536`), `splits = 512`, so the
partial matrix is `512·2048·4 = 4 MiB` written and read back: 8 MiB against ~1.9 GB of
activation traffic, 0.4%. At decode (`R = 16`), `splits = 1`, so it is 8 KiB, but it is
a **separate kernel launch** — the dominant cost at that size. Determinism is cheap in
bytes and expensive in launches.

### 2.4 Lower bounds for the benchmark shapes

Peak-BW lower bounds, bf16 table path, including table/weight/rstd/position terms, no
launch overhead:

| shape | traffic (fused fwd) | H100 | A100 | 4090 |
|---|---|---|---|---|
| decode `1×1×16×2048` | 151,624 B | 45.3 ns | 97.5 ns | 150.4 ns |
| prefill `8×512×16×2048` | 545,558,528 B | 162.9 µs | 350.8 µs | 541.2 µs |

For fwd+bwd the prefill traffic is 1.914 GB → 571.2 µs on H100. A kernel launch is
typically a few microseconds; at decode the memory work is **0.045 µs**, so decode
throughput is a launch-latency measurement. That is why the benchmark reports the
launch floor separately (`launch_floor` row, empty Triton kernel) and why the decode
timeline is the right `nsys` target.

These are lower bounds. Achieving them requires the memory system to be saturated at
`B=1, T=1, H=16`, which is impossible for a ~150 KiB working set: there are only 16 rows,
so at most 16 CTAs are launched (one per row), far fewer than the ~100+ needed to fill
an H100. Decode will be far below peak BW for that reason too, not only launch overhead.

---

## 3. Occupancy

### 3.1 Formula

For `threads = 32·warps`, register allocation granularity 256 registers per warp, and
per-SM limits `(regs=65536, threads_max, smem_max)`:

```
regs_block  = ceil(regs_per_thread · threads / 256) · 256
blocks_reg  = 65536 // regs_block
blocks_warp = threads_max // threads
blocks_smem = smem_max // max(shared_bytes, 1)
blocks      = min(blocks_reg, blocks_warp, blocks_smem)
occupancy   = blocks · threads / threads_max
```

Hardware constants used (documented per-SM limits, not measurements):

| GPU | sm_ | regs/SM | threads/SM | smem/SM |
|---|---|---|---|---|
| A100 | 80 | 65536 | 2048 | 164 KiB |
| H100 | 90 | 65536 | 2048 | 228 KiB |
| RTX 4090 | 89 | 65536 | 1536 | 100 KiB |

`benchmarks/static_compile.py` compiles each kernel with `triton.compile` for the
explicit `GPUTarget("cuda", arch, 32)`, then runs `ptxas -v` and parses the reported
registers and shared-memory bytes. No GPU is involved; this is the compiler's allocation,
not an achieved-occupancy counter.

### 3.2 Verified resource data

RMSNorm, bf16, best config per `D` (highest occupancy, then widest global access, then
fewest registers). Cells are `registers (occupancy)`:

| D | fwd A100 | fwd H100 | fwd 4090 | bwd_dx A100 | bwd_dx H100 | bwd_dx 4090 |
|---|---|---|---|---|---|---|
| 512 | 21 (100%) | 21 (100%) | 21 (100%) | 23 (100%) | 24 (100%) | 24 (100%) |
| 1024 | 26 (100%) | 24 (100%) | 25 (100%) | 32 (100%) | 32 (100%) | 35 (100%) |
| 2048 | 26 (100%) | 24 (100%) | 25 (100%) | 32 (100%) | 32 (100%) | 33 (100%) |
| 4096 | 26 (100%) | 24 (100%) | 25 (100%) | 32 (100%) | 32 (100%) | 33 (100%) |
| 8192 | 32 (100%) | 32 (100%) | 34 (100%) | 50 (50%) | 48 (50%) | 52 (66.7%) |

RoPE and fused at `D=2048`, bf16, 8 warps:

| kernel | layout / mode | A100 | H100 | 4090 | shared | ld/st bits |
|---|---|---|---|---|---|---|
| RoPE fwd | split / table | 24 (100%) | 24 (100%) | 24 (100%) | 0 B | 128/64 |
| RoPE fwd | interleaved / table | 26 (100%) | 26 (100%) | 26 (100%) | 0 B | 128/128 |
| RoPE fwd | interleaved / OTF | 32 (100%) | 36 (87.5%) | 36 (100%) | 0 B | 128/128 |
| fused fwd | split / table | 31 (100%) | 32 (100%) | 31 (100%) | 32 B | 128/64 |
| fused fwd | interleaved / table | 31 (100%) | 32 (100%) | 34 (100%) | 32 B | 128/128 |
| fused fwd | split / OTF | 45 (62.5%) | 44 (62.5%) | 44 (83.3%) | 32 B | 128/64 |
| fused fwd | interleaved / OTF | 45 (62.5%) | 45 (62.5%) | 45 (83.3%) | 32 B | 128/128 |
| fused bwd_dx | interleaved / OTF | 47 (62.5%) | 45 (62.5%) | 45 (83.3%) | 32 B | 128/128 |

239 of 243 rows have `spill stores = spill loads = 0`. The four exceptions are all the
same case — A100, RoPE, `D=2048`, on-the-fly cos/sin, 8 warps, both directions and both
layouts — and each reports 8 B of spill stores and 8 B of spill loads **per thread**
(2 KiB + 2 KiB per 256-thread CTA, against 4 KiB in + 4 KiB out for the row). That is L1
traffic, not HBM, but it is a real cost and the reason those four rows are called out.

### 3.3 What the alignment hint changes, and a table that was wrong

The interleaved kernel loads the whole row contiguously, splits even/odd elements with
`tl.reshape(row, (D/2, 2))` + `tl.split`, and recombines with `tl.join`. The first version
of this table compiled that kernel without telling Triton that `D` is a multiple of 16.
The compiler then could not prove the row base was 16-byte aligned, emitted
`st.global.b16` for the stores and a **4096 B shared-memory layout conversion**, and the
resulting occupancy story (“interleaved costs 4 KiB of shared memory”) was written into
this document. It was wrong: that binary is never launched.

With the alignment specialisation the JIT applies at launch (`tt.divisibility` on the
pointer arguments and on `D`), interleaved uses **0 B of shared memory** and
`st.global.v4.b32` stores. The table above is the corrected one, and
`static_compile.py` now mirrors `get_arg_specialization` so this cannot silently regress.
The only durable interleaved-vs-split difference is register count (26 vs 24 at
`D=2048`, table mode) and store width: interleaved writes the whole row in one statement
(128-bit), split-half writes two halves of 4 bf16 per thread (64-bit). Neither is a
4 KiB occupancy penalty.

`ld_bits`/`st_bits` were added to the CSV specifically so this claim is auditable rather
than narrative. A 16-bit store at `D=128` is expected: with one element per thread there
is nothing to vectorise.

### 3.4 Why 16 warps stop helping on the 4090

A 16-warp CTA is 512 threads. At `D=8192` the backward `dx` kernel compiles to 52
registers on the 4090, so a block needs `52·512 = 26,624` registers and only two fit in
64K (`53,248` used; three would need `79,872`). With 1536 threads/SM that is
`2·512/1536 = 66.7%` occupancy. The same kernel at `D=2048` is 24 registers and reaches
100%, and on A100/H100 the same 16-warp kernel is 50 and 48 registers, so two blocks of
512 threads is `1024/2048 = 50%` (three would need 76,800 and 73,728 registers, both over
the 64K limit). The three-block boundary on the 4090 is `3·512·R ≤ 65536`, i.e. `R ≤ 42`;
above that, 16 warps is worse than 8 on this card, and the data shows the crossover at
`D=8192`.

### 3.5 Is 100% occupancy necessary?

No. These are streaming kernels with 8–16 elements per thread and no reuse; 50%
occupancy (32 warps/SM) is generally enough to saturate HBM. The data shows the forward
kernels at 100% through `D=8192` on all three cards, the backward at 100% through
`D=4096`, and 50–67% at `D=8192`. The predicted penalty at `D=8192` is small; the
benchmark should confirm it. The thing to avoid is spilling, and outside the four A100
OTF rows it never happens.

---

## 4. Fusion trade-off

### 4.1 What fusion buys

- Removes a full activation round trip: `2·N·s` bytes per forward call, `4·N·s` over
  fwd+bwd. At prefill bf16 that is 512 MiB per forward at `8×512×16×2048`.
- Removes one kernel launch per direction. At decode, where memory time is <0.1 µs,
  this is the main benefit.
- Removes the need to save the normalised tensor for backward: only `rstd` (`4·R`
  bytes) is saved. A naive `torch.compile`d composition may save the intermediate for
  the RoPE backward, depending on the graph.

### 4.2 What fusion costs

- A larger kernel: 7 FLOP/element forward, 13 backward, more live registers (45–47 vs
  31–32 on A100). Occupancy drops from 100% to 62.5% on A100/H100 at `D=2048` with
  on-the-fly cos/sin; table-driven fused stays at 100%.
- The fused backward must recompute the rotation (`dn = Rᵀ·dy`) and the RMSNorm
  correction; there is no saved normalised tensor to reuse. That is why fused backward
  is 10 bytes/element (5 passes), not 6 (3 passes): the deterministic `dw` kernel
  re-reads `x` and `dy`.
- `dw` cannot be fused into the `dx` kernel without either atomics (non-deterministic)
  or a two-phase reduction. The implementation keeps a separate `dw` kernel, which is
  the right call for determinism but adds a launch.

### 4.3 When *not* to fuse

If the surrounding model already needs the normalised activation (e.g. for a residual
branch or an activation function), fusing RoPE into RMSNorm destroys that reuse and you
would recompute it. In that case keep RMSNorm separate and fuse RoPE into the consumer.
The fused op here is for the common Llama-style pattern where the normalised value is
used only by RoPE.

---

## 5. Autotune landscape

### 5.1 Search space

`benchmarks/bench.py --config-sweep` times RMSNorm forward over
`BLOCK ∈ {256, 512, 1024, 2048, 4096, 8192}` × `warps ∈ {4, 8, 16}` ×
`num_stages ∈ {1, 2, 3}` for `D ∈ {512, 2048, 8192}` and each dtype, writing
`config_sweep_<GPU>.csv` with achieved GB/s per `(BLOCK, num_warps, num_stages)`.
`num_stages` is included because it changes how Triton pipelines the row loop when
`BLOCK < D`; for the streaming kernels here it is expected to be flat, and a flat result
is worth recording rather than assuming. RoPE and fused use the heuristic
`BLOCK_H = next_pow2(D/2)` and `warps = warps_for(2·BLOCK_H)`; the static compile covers
those kernels at 4 and 8 warps. Extending the measured sweep to RoPE/fused is a one-day
follow-up, not a claim made here.

When `BLOCK < D`, the forward kernel's second pass re-reads the row from L1/L2 (the row
was just touched), so it does not double HBM traffic. It does add instructions and
register pressure. The natural choice is `BLOCK = min(8192, next_pow2(D))`, which is what
`_utils.block_for` does.

### 5.2 What the static data predicts

- `D ≤ 2048`: at least one config reaches 100% occupancy on all three architectures;
  expect a flat optimum and small differences between 4/8/16 warps.
- `D = 4096`: 100% forward and backward on all three cards at 16 warps.
- `D = 8192`: forward stays at 100%; backward is 50% on A100/H100 and 66.7% on the 4090.
  Occupancy, not spills, is the limit (four A100 OTF rows excepted).
- The heuristic picks 2/4/8/8/16 warps for `D=512/1024/2048/4096/8192`. The compiled
  grid only covers 4/8/16 warps; under the table's ordering (occupancy, then access
  width, then registers) the best configs are 4/4/8/16/16 for both forward and backward.
  That agrees with the heuristic at `D=1024`, `D=2048` and `D=8192`. At `D=4096` the
  forward is 100% either way, but the backward is 100% at 16 warps versus 62.5–83.3% at
  the heuristic's 8. It says nothing about the 2-warp choice at `D=512`, which is not in
  the compiled grid. Only the measured sweep can break these ties.

### 5.3 Expected gain

Because the kernels are memory-bound, already at high occupancy, and spill almost
nothing, the realistic autotune gain is single-digit percent, except for small-row decode
shapes where launch configuration and CTA count matter more. A measured sweep that shows a
large win would be surprising and worth investigating (e.g. a config that avoids a
layout conversion or improves sector utilisation).

---

## 6. Determinism

There are no atomics. `dw` is computed as:

```
partial[s, j] = Σ_{rows in split s} dy·x·rstd
dw[j]         = Σ_s partial[s, j]        # torch.sum
```

The split boundaries depend only on `rows`, so the reduction order is fixed. Forward
and backward are bit-identical across repeated calls in one process/device; the test
asserts this with `torch.equal`. The cost is the partial matrix (`splits·D` fp32) and a
second kernel, analysed in §2.3. Alternative designs:

- atomic `dw +=`: fastest, non-deterministic, and the reason many kernels cannot be
  bit-reproduced.
- one CTA per column tile, looping all rows: deterministic but scales poorly when
  `rows` is large and the tile count is small.
- cooperative groups / split-K with a fixed tree: deterministic and fast, but more
  code and architecture-specific.

The chosen design is the simplest deterministic one, and its overhead is negligible in
prefill.

---

## 7. Numerical validation

The reference computes in float64 and casts at the end, so fp32 comparisons are against
the true value, not another fp32 rounding. The measured parity (CPU interpreter, actual
Triton kernels) is in `README.md` and `benchmarks/results/parity.csv`. Two observations:

- fp32 max abs errors are ≤ 1.15 ULP at the largest magnitude, comfortably inside
  `atol=1e-5, rtol=1e-4` for these magnitudes.
- fused bf16 has `max rel = 1.97` at an output that crosses zero, but absolute error
  2^-5 and 0.57 ULP at max magnitude. Reporting only max rel would be misleading;
  reporting only ULP would hide the cancellation. Both are in the table.

`torch.autograd.gradcheck` in float64 is the strongest check: it catches sign errors,
missing `rstd²` terms, and the split-half `dw` store bug described in the README. The
fp32 finite-difference check is a second, independent check on the fused path with the
tolerance widened for fp32 cancellation (`rel < 2e-2` at a few coordinates).

The interpreter executes the real Triton IR, but it is not a GPU: it does not model
instruction selection, `cp.async`, or tensor-core bf16 rounding. The GPU run of
`make test` is the final word.

---

## 8. Profiler plan (not executed here)

`scripts/profile.sh` captures `ncu --set full` for Triton and ATen at the same shape;
`scripts/nsys.sh` captures a 200-iteration decode timeline. The metrics that would
confirm or falsify this analysis:

| question | ncu metric | expected if the model is right |
|---|---|---|
| Is it memory-bound? | `dram__throughput.avg.pct_of_peak_sustained_elapsed` | high (>60%) at prefill; low at decode |
| Does traffic match the model? | `dram__bytes_read.sum + dram__bytes_write.sum` | within ~10–20% of §2 |
| Are loads coalesced? | `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` / requests; `smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct` | near 100% for both layouts; interleaved should not be worse |
| Is occupancy achieved? | `sm__warps_active.avg.pct_of_peak_sustained_active` | close to the §3 table |
| Any spills? | `launch__registers_per_thread`, local memory counters | registers match ptxas; local traffic zero except the four A100 OTF rows |
| Launch gap at decode | `nsys` CUDA timeline, kernel start − API call | gap >> kernel duration at `B=1,T=1` |

A measured achieved BW far below peak with high occupancy would point to a latency or
sector-efficiency problem, not arithmetic. A `dram__bytes` count much above §2 would
mean write-allocate or table misses are real and the model needs a correction. A
sector-count difference between interleaved and split-half would show whether the
register-only layout conversion (`tl.split`/`tl.join`) is as cheap as the PTX suggests.

---

## 9. Negative results and limitations

- **No GPU measurement exists in this checkout.** Every timing/bandwidth/profiler number
  is absent by design. `make bench` refuses to run on CPU.
- **fp16 exact parity is empirical, not guaranteed.** The test happened to round
  identically to the fp64 reference at this shape; do not generalise it to all inputs.
- **Fused bf16 max relative error is large near zero.** This is cancellation, not a bug;
  the absolute/ULP numbers are the meaningful ones.
- **Interleaved RoPE is only argued to be coalescing-neutral.** It uses 0 B of shared
  memory and 128-bit accesses, but the sector-count comparison against split-half is a
  measurement (`ncu`) that is not in this checkout.
- **The fused kernel does not fuse `dw`.** Doing so would require atomics or a
  cooperative reduction; the deterministic choice costs a launch.
- **Autotuning is not exhaustive.** The measured sweep covers RMSNorm forward; RoPE and
  fused rely on a heuristic plus static occupancy data.
- **Two-GPU comparison is not done.** The harness keys results by device and can be run
  on two hosts, but no such run is included.

## 10. Reproduce

```bash
# CPU-only, real kernels through the interpreter
python -m pytest -q tests

# GPU host
bash scripts/remote.sh          # test + static + bench + ncu if available
python benchmarks/bench.py --config-sweep
python benchmarks/roofline.py   # measured points now appear
bash scripts/profile.sh
bash scripts/nsys.sh
```

The static table is regenerated by `python benchmarks/static_compile.py` on any machine
with `ptxas` (CUDA toolkit installed) and no GPU.
