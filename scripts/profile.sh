#!/usr/bin/env bash
# Nsight Compute reports used in the README / ANALYSIS.
#
#   bash scripts/profile.sh
#
# Requires `ncu` on PATH and permission to read performance counters
# (on some machines: sudo or `nvidia-smi -pm 1` + admin).
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=benchmarks/results/ncu
mkdir -p "$OUT"
command -v ncu >/dev/null || { echo "ncu not found on PATH" >&2; exit 1; }

PROFILE="python benchmarks/profile_one.py"
COMMON="--target-processes all --set full --launch-skip 1 --launch-count 1"

# Triton RMSNorm vs the native ATen kernel, same shape/dtype, side by side.
ncu $COMMON --kernel-name regex:.*rms.* -o "$OUT/rmsnorm_triton" \
    $PROFILE --op rmsnorm --impl triton --shape 8,512,16,2048 --dtype bf16 --iters 3

ncu $COMMON --kernel-name regex:.*[Rr][Mm][Ss].* -o "$OUT/rmsnorm_native" \
    $PROFILE --op rmsnorm --impl native --shape 8,512,16,2048 --dtype bf16 --iters 3

# RoPE and the fused kernel.
ncu $COMMON --kernel-name regex:.*rope.* -o "$OUT/rope_triton" \
    $PROFILE --op rope --impl triton --shape 8,512,16,2048 --dtype bf16 --iters 3

ncu $COMMON --kernel-name regex:.*fused.* -o "$OUT/fused_triton" \
    $PROFILE --op fused --impl triton --shape 8,512,16,2048 --dtype bf16 --iters 3

# Text summaries that are small enough to commit.
for f in "$OUT"/*.ncu-rep; do
    ncu --import "$f" --page details > "${f%.ncu-rep}.txt" || true
done
echo "wrote $OUT/*.ncu-rep and *.txt"
