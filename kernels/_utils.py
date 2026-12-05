"""Small shared helpers: Triton availability, launch heuristics, dtype policy.

The repo has to be honest about where it is running.  `triton_active()` is true on a
CUDA device, and also when ``TRITON_INTERPRET=1`` is set.  The latter lets a CPU-only
machine execute the *actual* Triton kernels through Triton's interpreter, which is how
the correctness suite in this checkout was validated before any GPU existed.  When
neither is available the public ops fall back to a pure-PyTorch mirror of the same
algebra; that path is for smoke tests only and is labelled as such in the benchmark
CSV (``impl=fallback``).
"""

from __future__ import annotations

import os

import torch

try:  # pragma: no cover - import is environment dependent
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    HAS_TRITON = False


def triton_active() -> bool:
    """True when kernels can actually execute (real CUDA or the CPU interpreter)."""
    if not HAS_TRITON:
        return False
    if os.environ.get("TRITON_INTERPRET", "0") == "1":
        return True
    return torch.cuda.is_available()


def next_power_of_2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def block_for(d: int, cap: int = 8192) -> int:
    """Column tile for a row of width ``d``.

    Capped at 8192 so a row is never a single register-resident vector on a card where
    that would spill.  For d > cap the kernels loop over tiles; the second pass then
    re-reads the row from L1/L2 rather than HBM (see ANALYSIS.md, memory hierarchy).
    """
    return min(cap, max(32, next_power_of_2(d)))


def warps_for(block: int) -> int:
    """Heuristic warps per program.

    The unit of work is one row.  Keeping ~256 elements per warp gives 8 elements per
    thread for the common D=2048 bf16 case, which vectorises to 128-bit loads.
    """
    if block <= 512:
        return 2
    if block <= 1024:
        return 4
    if block <= 4096:
        return 8
    return 16


def is_f64(x: torch.Tensor) -> bool:
    return x.dtype == torch.float64


def acc_dtype(x: torch.Tensor) -> torch.dtype:
    """fp64 inputs accumulate in fp64 (for gradcheck); everything else in fp32.

    fp16/bf16 must never accumulate in their own dtype: ``x*x`` overflows above 255
    in fp16, and the reduction loses most of its mantissa.
    """
    return torch.float64 if x.dtype == torch.float64 else torch.float32
