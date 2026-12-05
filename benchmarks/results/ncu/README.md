# Profiler evidence: what belongs here

**This directory is intentionally empty of profiler captures.** The build machine has
no NVIDIA GPU (`torch 2.9.1+cpu`, no `nvidia-smi`, no driver), so `ncu` and `nsys`
cannot attach to anything. Nothing in this repo invents a trace. This file records
exactly what the GPU run should drop here and how it is produced, so the evidence can
be checked by filename once it exists.

## Produce it

```bash
# best RMSNorm config + the native PyTorch kernel, side by side, replay mode
bash scripts/profile.sh          # -> ncu/rmsnorm_triton.ncu-rep, ncu/rmsnorm_native.ncu-rep,
                                 #    ncu/rope_triton.ncu-rep,  ncu/fused_triton.ncu-rep
                                 #    plus a .txt import of each
# decode-regime launch gaps
bash scripts/nsys.sh             # -> nsys_decode.nsys-rep, nsys_decode.txt
```

`scripts/profile.sh` filters with `--kernel-name regex:.*rms.*` for the Triton kernel and
`regex:.*[Rr][Mm][Ss].*` for the ATen kernel (the names differ by vendor/version), so the
same command captures both for the side-by-side comparison. Metrics requested (all in
the `.txt` summary produced by `ncu --import ... --page details`, so no GUI is needed):

| Metric | Why it is here |
|---|---|
| `gpu__time_duration.sum` | wall time, cross-checks the CUDA-event medians |
| `dram__bytes_read.sum`, `dram__bytes_write.sum` | actual HBM traffic vs the model in `ANALYSIS.md` §2 |
| `dram__throughput.avg.pct_of_peak_sustained_elapsed` | the achieved-BW claim, measured by the hardware counters rather than inferred |
| `lts__t_sector_hit_rate.pct` | L2 hit rate; proves the cos/sin table and `w` stay cached |
| `smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct` | 32-byte sector utilisation; a value below 100% means uncoalesced rows |
| `smsp__warps_active.avg.pct_of_peak_sustained_active` | achieved occupancy vs the static `ptxas` occupancy in `static_compile.csv` |
| `smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct` | dominant stall reason expected for a streaming kernel |
| `launch__registers_per_thread`, `launch__shared_mem_per_block_static` | confirms the built kernel matches the static compile |

## What "good" looks like

For RMSNorm forward at `D=2048`, bf16, prefill, the expected shape of the report is:
DRAM throughput 70–90% of peak, long-scoreboard stalls dominant, L2 hit rate low for
`x`/`y` (streaming) and high for `w`, sector utilisation ≈100%, and occupancy close to
the `ptxas` number. If DRAM throughput comes out below ~70% while occupancy is high,
the likely cause is a row stride that breaks 128-bit vectorisation, which the
`ld_bits` column of `static_compile.csv` already flags statically.

For decode (`B=1, T=1, H=16, D=2048`), the `nsys` timeline is the interesting one: the
kernel duration is comparable to the gap between launches, which is why the benchmark
also reports the empty-kernel launch floor.
