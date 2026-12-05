"""Offline kernel compilation + ptxas resource accounting.

Why this exists
---------------
A GPU is not always available, but PTX generation and register allocation are not GPU
work: ``triton.compile`` targets an explicit ``GPUTarget`` and ``ptxas`` reports the
resources the compiled kernel needs.  This script compiles every kernel/layout/config
for sm_80 (A100), sm_89 (RTX 4090 / L4) and sm_90 (H100), then computes the occupancy
implied by those registers, shared memory and warp limits.

The compile reproduces the JIT's alignment specialisation: pointer arguments are marked
16-byte aligned (as a real ``torch`` allocation is) and so are int arguments whose launch
value is a multiple of 16 (here ``D``).  Without that, the compiler cannot prove the row
stride is aligned and emits scalar 16-bit accesses, which is not the kernel that runs.

It also records the widest global load/store in the generated PTX (``ld_bits`` /
``st_bits``), so "the loads are 128-bit" is a compiler fact in the CSV, not a guess.

It does **not** measure time or bandwidth.  It is the silicon budget, not a benchmark.
The output (``benchmarks/results/static_compile.{csv,md}``) is what feeds the occupancy
section of ANALYSIS.md.

Usage::

    python benchmarks/static_compile.py
    python benchmarks/static_compile.py --arch 90

``--arch`` is for exploring one target; it overwrites the committed CSV with just that
arch.  Run without arguments to regenerate the full 243-row table.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

os.environ.pop("TRITON_INTERPRET", None)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import triton
from triton.backends.compiler import GPUTarget

import importlib

rmsnorm = importlib.import_module("kernels.rmsnorm")
rope = importlib.import_module("kernels.rope")
fused = importlib.import_module("kernels.fused")
from kernels._utils import block_for, warps_for


ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "benchmarks" / "results"

# name, arch, shared-memory per SM (KiB), max threads per SM
ARCHS = {
    "A100": (80, 164, 2048),
    "RTX4090": (89, 100, 1536),
    "H100": (90, 228, 2048),
}

def _find_ptxas() -> str | None:
    env = os.environ.get("PTXAS")
    if env:
        return env
    system = shutil.which("ptxas")
    if system:
        return system
    # Triton ships its own ptxas; use it so `make static` works on a GPU box that has
    # a driver but no system CUDA toolkit.  Windows uses ptxas.exe.
    base = Path(triton.__file__).resolve().parent / "backends" / "nvidia" / "bin"
    for name in ("ptxas", "ptxas.exe"):
        cand = base / name
        if cand.exists():
            return str(cand)
    return r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\ptxas.exe"


PTXAS = Path(_find_ptxas() or "")


@dataclass
class Job:
    kernel: str
    fn: object
    signature: dict
    constexprs: dict
    num_warps: int
    num_stages: int = 1
    dtype: str = "bf16"
    shape: str = ""
    layout: str = "-"
    otf: bool = False
    # Runtime int arguments whose value is a multiple of 16 at launch.  The Triton JIT
    # specialises these (``get_arg_specialization`` -> "D") and so must the offline
    # compile, otherwise the PTX is compiled for unaligned row strides.
    divisible: dict = field(default_factory=dict)


def _fwd_rms(d: int, dtype: str, warps: int, block: int) -> Job:
    sig = {
        "X": f"*{dtype}", "W": f"*{dtype}", "Y": f"*{dtype}", "RSTD": "*fp32",
        "N": "constexpr", "eps": "fp32", "F64": "constexpr", "BLOCK": "constexpr",
    }
    return Job("rmsnorm_fwd", rmsnorm._rmsnorm_fwd_kernel, sig,
               {"N": d, "F64": False, "BLOCK": block}, warps,
               dtype=dtype, shape=f"D={d}", layout="row")


def _bwd_dx(d: int, dtype: str, warps: int, block: int) -> Job:
    sig = {
        "X": f"*{dtype}", "DY": f"*{dtype}", "W": f"*{dtype}", "DX": f"*{dtype}",
        "RSTD": "*fp32", "N": "constexpr", "F64": "constexpr", "BLOCK": "constexpr",
    }
    return Job("rmsnorm_bwd_dx", rmsnorm._rmsnorm_bwd_dx_kernel, sig,
               {"N": d, "F64": False, "BLOCK": block}, warps,
               dtype=dtype, shape=f"D={d}", layout="row")


def _bwd_dw(d: int, dtype: str, warps: int, block: int) -> Job:
    sig = {
        "X": f"*{dtype}", "DY": f"*{dtype}", "RSTD": "*fp32", "DW": "*fp32",
        "N": "constexpr", "M": "i32", "F64": "constexpr", "ROWS_PER": "constexpr",
        "BLOCK": "constexpr",
    }
    return Job("rmsnorm_bwd_dw", rmsnorm._rmsnorm_bwd_dw_kernel, sig,
               {"N": d, "F64": False, "ROWS_PER": 128, "BLOCK": block}, warps,
               dtype=dtype, shape=f"D={d}", layout="row")


def _rope_fwd(d: int, dtype: str, layout: str, otf: bool, warps: int, bh: int) -> Job:
    sig = {
        "X": f"*{dtype}", "COS": "*fp32", "SIN": "*fp32", "INV_FREQ": "*fp32",
        "POS": "*i64", "Y": f"*{dtype}", "D": "i32",
        "HALF": "constexpr", "BLOCK_H": "constexpr", "INTERLEAVED": "constexpr",
        "ON_THE_FLY": "constexpr", "F64": "constexpr", "H": "i32",
    }
    return Job("rope_fwd", rope._rope_fwd_kernel, sig,
               {"HALF": d // 2, "BLOCK_H": bh, "INTERLEAVED": layout == "interleaved",
                "ON_THE_FLY": otf, "F64": False},
               warps, dtype=dtype, shape=f"D={d}", layout=layout, otf=otf,
               divisible={"D": d})


def _rope_bwd(d: int, dtype: str, layout: str, otf: bool, warps: int, bh: int) -> Job:
    sig = {
        "DY": f"*{dtype}", "COS": "*fp32", "SIN": "*fp32", "INV_FREQ": "*fp32",
        "POS": "*i64", "DX": f"*{dtype}", "D": "i32",
        "HALF": "constexpr", "BLOCK_H": "constexpr", "INTERLEAVED": "constexpr",
        "ON_THE_FLY": "constexpr", "F64": "constexpr", "H": "i32",
    }
    return Job("rope_bwd", rope._rope_bwd_kernel, sig,
               {"HALF": d // 2, "BLOCK_H": bh, "INTERLEAVED": layout == "interleaved",
                "ON_THE_FLY": otf, "F64": False},
               warps, dtype=dtype, shape=f"D={d}", layout=layout, otf=otf,
               divisible={"D": d})


def _fused_fwd(d: int, dtype: str, layout: str, otf: bool, warps: int, bh: int) -> Job:
    sig = {
        "X": f"*{dtype}", "W": f"*{dtype}", "COS": "*fp32", "SIN": "*fp32",
        "INV_FREQ": "*fp32", "POS": "*i64", "Y": f"*{dtype}", "RSTD": "*fp32",
        "D": "i32", "HALF": "constexpr", "BLOCK_H": "constexpr",
        "INTERLEAVED": "constexpr", "ON_THE_FLY": "constexpr", "F64": "constexpr",
        "H": "i32", "eps": "fp32",
    }
    return Job("fused_fwd", fused._fused_fwd_kernel, sig,
               {"HALF": d // 2, "BLOCK_H": bh, "INTERLEAVED": layout == "interleaved",
                "ON_THE_FLY": otf, "F64": False},
               warps, dtype=dtype, shape=f"D={d}", layout=layout, otf=otf,
               divisible={"D": d})


def _fused_bwd(d: int, dtype: str, layout: str, otf: bool, warps: int, bh: int) -> Job:
    sig = {
        "X": f"*{dtype}", "DY": f"*{dtype}", "W": f"*{dtype}", "COS": "*fp32",
        "SIN": "*fp32", "INV_FREQ": "*fp32", "POS": "*i64", "RSTD": "*fp32",
        "DX": f"*{dtype}", "D": "i32", "HALF": "constexpr", "BLOCK_H": "constexpr",
        "INTERLEAVED": "constexpr", "ON_THE_FLY": "constexpr", "F64": "constexpr",
        "H": "i32",
    }
    return Job("fused_bwd_dx", fused._fused_bwd_dx_kernel, sig,
               {"HALF": d // 2, "BLOCK_H": bh, "INTERLEAVED": layout == "interleaved",
                "ON_THE_FLY": otf, "F64": False},
               warps, dtype=dtype, shape=f"D={d}", layout=layout, otf=otf,
               divisible={"D": d})


def jobs() -> list[Job]:
    out: list[Job] = []
    # RMSNorm: the D sweep + the autotune grid at the most important shape.
    for d in (512, 1024, 2048, 4096, 8192):
        b = block_for(d)
        for w in (4, 8, 16):
            if w * 32 * 8 > b * 4:  # don't launch 16 warps for 512 elements
                continue
            out.append(_fwd_rms(d, "bf16", w, b))
            out.append(_bwd_dx(d, "bf16", w, b))
        out.append(_bwd_dw(d, "bf16", 8, min(1024, b)))
    for w in (4, 8, 16):
        out.append(_fwd_rms(2048, "bf16", w, 1024))
        out.append(_fwd_rms(2048, "fp32", w, 2048))
    for w in (4, 8):
        out.append(_fwd_rms(8192, "bf16", w, 4096))

    # RoPE: both layouts, table and on-the-fly.
    for d in (128, 2048):
        bh = block_for(d // 2)
        for layout in ("interleaved", "split_half"):
            for otf in (False, True):
                for w in (4, 8):
                    out.append(_rope_fwd(d, "bf16", layout, otf, w, bh))
                    out.append(_rope_bwd(d, "bf16", layout, otf, w, bh))

    # Fused: the shape where the intermediate would be largest.
    for layout in ("interleaved", "split_half"):
        for otf in (False, True):
            out.append(_fused_fwd(2048, "bf16", layout, otf, 8, 1024))
            out.append(_fused_bwd(2048, "bf16", layout, otf, 8, 1024))
    return out


_VEC = re.compile(r"\.v(\d)\.([bfsu])(\d+)")
_SCALAR = re.compile(r"\.([bfsu])(\d+)$")


def vec_stats(ptx: str) -> dict:
    """Widest global-memory access emitted, in bits, plus instruction counts.

    A 128-bit access is what you want for fp32 (4 lanes) and bf16 (8 lanes).  This is
    read straight from the generated PTX, so it is a property of the compiled binary,
    not a guess about what the compiler probably did.
    """
    loads, stores = [], []
    for tok in re.findall(r"\b(?:ld|st)\.global[a-zA-Z0-9_.:]*", ptx):
        (loads if tok.startswith("ld") else stores).append(tok)

    def widest(tokens: list[str]) -> int:
        best = 0
        for tok in tokens:
            m = _VEC.search(tok)
            if m:
                best = max(best, int(m.group(1)) * int(m.group(3)))
                continue
            m = _SCALAR.search(tok)
            if m:
                best = max(best, int(m.group(2)))
        return best

    return {"ld_bits": widest(loads), "st_bits": widest(stores),
            "n_ld": len(loads), "n_st": len(stores)}


def _attrs(job: Job) -> dict:
    """Tell the compiler which arguments are 16-byte aligned, exactly as the JIT does.

    Without this the compiler must assume unaligned pointers and emits scalar
    ``ld.global.b16`` instead of ``ld.global.v4.b32``.  ``triton.runtime`` builds the
    same map from real tensor ``data_ptr() % 16`` and from int arguments that are
    multiples of 16 when a kernel is launched.
    """
    out = {}
    for i, name in enumerate(job.fn.arg_names):
        ty = job.signature.get(name)
        if ty is None:
            continue
        if isinstance(ty, str) and ty.startswith("*"):
            out[(i,)] = [["tt.divisibility", 16]]
        elif name in job.divisible and job.divisible[name] % 16 == 0:
            out[(i,)] = [["tt.divisibility", 16]]
    return out


def compile_one(job: Job, arch: int, workdir: Path) -> dict:
    src = triton.compiler.ASTSource(
        job.fn, job.signature, job.constexprs,
        attrs=_attrs(job),
    )
    cc = triton.compile(
        src,
        target=GPUTarget("cuda", arch, 32),
        options={"num_warps": job.num_warps, "num_stages": job.num_stages},
    )
    ptx = workdir / f"{job.kernel}_{arch}_{job.dtype}_{job.shape.replace('=', '')}_{job.layout}_{job.otf}_{job.num_warps}.ptx"
    cubin = ptx.with_suffix(".cubin")
    ptx.write_text(cc.asm["ptx"])
    ptxas_arch = "sm_90a" if arch == 90 else f"sm_{arch}"
    proc = subprocess.run(
        [str(PTXAS), "-v", f"-arch={ptxas_arch}", str(ptx), "-o", str(cubin)],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ptxas failed for {job.kernel}: {proc.stderr or proc.stdout}")
    text = proc.stdout + proc.stderr
    regs = int(re.search(r"Used (\d+) registers", text).group(1))
    spill_store = int(re.search(r"(\d+) bytes spill stores", text).group(1))
    spill_load = int(re.search(r"(\d+) bytes spill loads", text).group(1))
    return {
        "shared": int(cc.metadata.shared),
        "regs": regs,
        "spill_store": spill_store,
        "spill_load": spill_load,
        **vec_stats(cc.asm["ptx"]),
    }


def occupancy(arch: int, regs: int, shared: int, warps: int) -> dict:
    _, smem_kib, max_threads = ARCHS_BY_ARCH[arch]
    threads = warps * 32
    regs_block = ((regs * threads + 255) // 256) * 256
    blocks_reg = 65536 // max(regs_block, 1)
    blocks_warp = max_threads // threads
    blocks_smem = smem_kib * 1024 // shared if shared else 10**6
    blocks = max(1, min(blocks_reg, blocks_warp, blocks_smem))
    return {
        "blocks_reg": blocks_reg,
        "blocks_warp": blocks_warp,
        "blocks_smem": min(blocks_smem, 10**6),
        "blocks": blocks,
        "occupancy": 100.0 * blocks * threads / max_threads,
    }


ARCHS_BY_ARCH = {v[0]: v for v in ARCHS.values()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", type=int, choices=[80, 89, 90], action="append")
    args = ap.parse_args()
    if not PTXAS.exists():
        raise SystemExit(
            f"ptxas not found at {PTXAS}. Set PTXAS=/path/to/ptxas or install the CUDA toolkit."
        )
    selected = args.arch or [80, 89, 90]
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        for name, (arch, _smem, _threads) in ARCHS.items():
            if arch not in selected:
                continue
            for job in jobs():
                res = compile_one(job, arch, work)
                occ = occupancy(arch, res["regs"], res["shared"], job.num_warps)
                rows.append({
                    "gpu": name, "arch": arch, "kernel": job.kernel,
                    "dtype": job.dtype, "shape": job.shape, "layout": job.layout,
                    "on_the_fly": int(job.otf), "num_warps": job.num_warps,
                    "num_stages": job.num_stages, "block": job.constexprs.get("BLOCK", job.constexprs.get("BLOCK_H", "")),
                    "shared_bytes": res["shared"], "regs": res["regs"],
                    "spill_store": res["spill_store"], "spill_load": res["spill_load"],
                    "ld_bits": res["ld_bits"], "st_bits": res["st_bits"],
                    "n_ld": res["n_ld"], "n_st": res["n_st"],
                    **occ,
                })
                print(f"{name:8s} {job.kernel:16s} {job.shape:8s} {job.layout:11s} "
                      f"w={job.num_warps:2d} regs={res['regs']:3d} "
                      f"spill={res['spill_store']+res['spill_load']:4d}B "
                      f"ld/st={res['ld_bits']}/{res['st_bits']}b "
                      f"occ={occ['occupancy']:5.1f}%")

    csv_path = OUT / "static_compile.csv"
    rows.sort(key=lambda r: (r["gpu"], r["kernel"], r["shape"], r["layout"],
                             r["on_the_fly"], r["dtype"], r["block"], r["num_warps"]))
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    md_path = OUT / "static_compile.md"
    with md_path.open("w") as fh:
        fh.write("# Static compile: registers / shared memory / occupancy\n\n")
        fh.write("Generated by `python benchmarks/static_compile.py`. Not a timing result.\n\n")
        fh.write("| GPU | kernel | dtype | shape | layout | otf | warps | BLOCK | regs | spill B | shared B | ld bits | st bits | blocks/SM | occupancy |\n")
        fh.write("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            fh.write(
                f"| {r['gpu']} | {r['kernel']} | {r['dtype']} | {r['shape']} | {r['layout']} | "
                f"{r['on_the_fly']} | {r['num_warps']} | {r['block']} | {r['regs']} | "
                f"{r['spill_store'] + r['spill_load']} | {r['shared_bytes']} | "
                f"{r['ld_bits']} | {r['st_bits']} | "
                f"{r['blocks']} | {r['occupancy']:.1f}% |\n"
            )
    print(f"\nwrote {csv_path} and {md_path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
