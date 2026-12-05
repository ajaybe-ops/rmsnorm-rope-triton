#!/usr/bin/env bash
# Decode-regime timeline: the point is the gap between the start event and the kernel,
# i.e. launch overhead at B=1,T=1.  Upload the .nsys-rep to Nsight Systems or run
# `nsys stats` for the table.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=benchmarks/results
mkdir -p "$OUT"
command -v nsys >/dev/null || { echo "nsys not found on PATH" >&2; exit 1; }

nsys profile --force-overwrite=true --trace=cuda,nvtx --sample=none \
    --cpuctxsw=none -o "$OUT/nsys_decode" \
    python benchmarks/profile_one.py --op rmsnorm --impl triton \
    --shape 1,1,16,2048 --dtype bf16 --iters 200

nsys stats --report cuda_gpu_kern_sum --format csv \
    "$OUT/nsys_decode.nsys-rep" > "$OUT/nsys_decode_kern_sum.csv"
echo "wrote $OUT/nsys_decode.nsys-rep and nsys_decode_kern_sum.csv"
