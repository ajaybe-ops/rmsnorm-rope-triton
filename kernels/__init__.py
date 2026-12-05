"""Triton RMSNorm + RoPE kernels.

Public API::

    from kernels import rmsnorm, rope, fused_rmsnorm_rope, build_rope_tables

All three are ``torch.autograd.Function`` wrappers with analytic backward passes.
"""

from .reference import build_rope_tables
from .rmsnorm import rmsnorm, rmsnorm_backward_triton, rmsnorm_forward_triton
from .rope import rope, rope_backward_triton, rope_forward_triton
from .fused import fused_rmsnorm_rope, fused_backward_triton, fused_forward_triton

__all__ = [
    "rmsnorm",
    "rope",
    "fused_rmsnorm_rope",
    "build_rope_tables",
    "rmsnorm_forward_triton",
    "rmsnorm_backward_triton",
    "rope_forward_triton",
    "rope_backward_triton",
    "fused_forward_triton",
    "fused_backward_triton",
]
