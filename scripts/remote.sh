#!/usr/bin/env bash
# One-shot bootstrap for a rented GPU box (RunPod / Vast / Lambda / any Ubuntu + driver).
#
#   scp -r rmsnorm-rope-triton root@<host>:/workspace/
#   ssh root@<host> 'cd /workspace/rmsnorm-rope-triton && bash scripts/remote.sh'
#
# Then the same three commands from the README work:
#   pip install -r requirements.txt && make test && make bench
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== environment =="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || {
    echo "FATAL: no NVIDIA driver. Run this on the GPU host, not locally." >&2
    exit 1
}

python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
pip install --upgrade pip -q

# cu126 needs driver >= 525 on Linux, so the documented >= 550 is covered.  There is no
# cu124 build of torch 2.9.1 (the cu124 index stops at 2.6.0); cu128 would need >= 570.
pip install -q --index-url https://download.pytorch.org/whl/cu126 torch==2.9.1
pip install -q -r requirements.txt

python - <<'PY'
import torch, triton
assert torch.cuda.is_available(), "torch cannot see a CUDA device"
p = torch.cuda.get_device_properties(0)
print(f"gpu    : {p.name}  {p.total_memory/2**30:.1f} GiB  {p.multi_processor_count} SMs")
print(f"torch  : {torch.__version__}  cuda {torch.version.cuda}")
print(f"triton : {triton.__version__}")
PY

echo
echo "== correctness + float64 gradcheck =="
make test

echo
echo "== static register/shared-memory accounting =="
make static

echo
echo "== timed sweep + plots =="
make bench

echo
if command -v ncu >/dev/null; then
    echo "== ncu reports =="
    bash scripts/profile.sh || echo "ncu capture failed (permissions?) — continuing"
else
    echo "ncu not installed; skipping profiler reports"
fi

echo
echo "done. Results: benchmarks/results/, plots/"
