# `benchmarks/results/` contents

| File | Produced by | What it is |
|---|---|---|
| `static_compile.csv` | `python benchmarks/static_compile.py` | One row per compiled kernel/config/arch. Registers, spills, shared memory, occupancy from `ptxas -v`, and the widest global load/store in the generated PTX. **Real compiler data, not timing.** |
| `static_compile.md` | same | The same table in markdown. |
| `parity.csv` | `WRITE_PARITY=1 pytest tests/test_correctness.py::test_parity_report` | Max abs / max rel / significant-rel / ULP-at-max for every dtype and op, on the machine that ran the tests. |
| `bench_<GPU>.csv` | `python benchmarks/bench.py` | **Not present in this checkout** (no CUDA device). One row per op × shape × dtype × implementation, with median/p5/p95 and derived GB/s. |
| `bench_<GPU>.json` | same | Device name, driver/torch/triton versions, iteration counts, exact argv. |
| `config_sweep_<GPU>.csv` | `python benchmarks/bench.py --config-sweep` | `(BLOCK, num_warps, num_stages)` sweep for RMSNorm forward, with achieved GB/s per config. |
| `ncu/*.ncu-rep`, `ncu/*.txt` | `bash scripts/profile.sh` | Nsight Compute reports and text summaries. See `ncu/README.md` for what will land here and why it is empty in this checkout. |
| `nsys_decode*` | `bash scripts/nsys.sh` | Decode-regime Nsight Systems timeline. Not present here. |

Every `bench_<GPU>.csv` carries the peak-bandwidth constant used for `% peak` in the
adjacent JSON (`spec` field). Those constants are spec-sheet values, not measurements.

`benchmarks/roofline.py` globs `bench_*.csv`; running it on a machine with no benchmark data
emits the analytic roofline model plus the static-occupancy figure, and nothing else.
