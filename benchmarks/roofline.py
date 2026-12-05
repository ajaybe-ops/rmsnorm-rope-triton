"""Roofline and speedup plots, generated only from committed CSVs.

If ``benchmarks/results/bench_*.csv`` exists, every measured Triton point is plotted
against the theoretical roofline for its GPU.  If no benchmark has been run (e.g. on a
CPU-only checkout), the script still emits ``plots/roofline_model.png``: the model,
the ridge points, and the analytic arithmetic intensities, explicitly annotated as
unmeasured.  It never fabricates measured points.

Usage::

    python benchmarks/roofline.py
    python benchmarks/roofline.py --csv benchmarks/results/bench_H100.csv
"""

from __future__ import annotations

import argparse
import csv
import glob
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT = ROOT / "plots"
RESULTS = ROOT / "benchmarks" / "results"

# Must match benchmarks/bench.py.  These are spec-sheet constants, not measurements.
GPUS = {
    "A100": dict(bw=1555e9, dense_bf16=312e12, fp32=19.5e12),
    "H100": dict(bw=3350e9, dense_bf16=989e12, fp32=67.0e12),
    "RTX 4090": dict(bw=1008e9, dense_bf16=165.2e12, fp32=82.6e12),
    "L4": dict(bw=300e9, dense_bf16=121e12, fp32=30.3e12),
    "T4": dict(bw=320e9, dense_bf16=65e12, fp32=8.1e12),
}

# Analytic intensities (FLOP/byte) for bf16 tensors, computed from the byte counts in
# benchmarks/bench.py::traffic_bytes.  See ANALYSIS.md for the derivation.
MODEL_POINTS = [
    ("RMSNorm fwd", 4 / 4),          # 4 FLOP / 4 B
    ("RMSNorm fwd+bwd", 14 / 14),    # 14 FLOP / 14 B (dw re-reads x and dy)
    ("RoPE fwd", 3 / 4),
    ("Fused fwd", 7 / 4),
    ("Fused fwd+bwd", 20 / 14),
]


def roofline_y(x, spec, dtype="bf16"):
    peak = spec["fp32"] if dtype == "fp32" else spec["dense_bf16"]
    return [min(peak, xi * spec["bw"]) / 1e12 for xi in x]


def plot_model():
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharey=False)
    xs = [10 ** (i / 40) for i in range(-40, 161)]  # 0.1 .. 1000
    for ax, (name, spec) in zip(axes, [("A100", GPUS["A100"]), ("H100", GPUS["H100"]),
                                       ("RTX 4090", GPUS["RTX 4090"])]):
        ax.plot(xs, roofline_y(xs, spec), color="black", lw=2, label="roofline (bf16)")
        ax.plot(xs, roofline_y(xs, spec, "fp32"), color="gray", lw=1.2, ls="--",
                label="roofline (fp32)")
        ridge = spec["dense_bf16"] / spec["bw"]
        ax.axvline(ridge, color="tab:red", ls=":", lw=1.2)
        ax.axhline(spec["dense_bf16"] / 1e12, color="tab:red", ls=":", lw=1.0)
        ax.annotate(f"ridge = {ridge:.1f} FLOP/B", (ridge, spec["dense_bf16"] / 1e12),
                    xytext=(6, -14), textcoords="offset points", fontsize=8,
                    color="tab:red")
        ax.text(0.03, 0.93, f"peak BW {spec['bw']/1e9:.0f} GB/s",
                transform=ax.transAxes, fontsize=8, color="tab:blue")
        # Analytic operating intensities: marks on the x-axis, not measured FLOP/s.
        base_y = 0.065
        for label, ai in MODEL_POINTS:
            ax.scatter([ai], [base_y], marker="|", s=180, color="tab:green", zorder=5)
        ax.scatter([], [], marker="|", s=180, color="tab:green",
                   label="green ticks = analytic AI, 0.75-2.0 FLOP/B")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.1, 1000)
        ax.set_ylim(0.05, spec["dense_bf16"] / 1e12 * 2.5)
        ax.set_xlabel("Arithmetic intensity (FLOP/byte)")
        ax.set_ylabel("Attainable FLOP/s (TFLOP/s)")
        ax.set_title(f"{name}: peak BW {spec['bw']/1e9:.0f} GB/s, "
                     f"peak bf16 {spec['dense_bf16']/1e12:.0f} TFLOP/s")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle(
        "ANALYTIC roofline — NO MEASURED POINTS (no CUDA device in the build environment).\n"
        "Green ticks are derived intensities; run make bench on a GPU to populate measured points.",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "roofline_model.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"wrote {path}")


def load_rows(paths):
    rows = []
    for p in paths:
        with open(p, newline="") as fh:
            for r in csv.DictReader(fh):
                r["__source"] = str(p)
                rows.append(r)
    return rows


def plot_static():
    """Occupancy / register pressure from the offline ptxas run (real, not modelled)."""
    path = RESULTS / "static_compile.csv"
    if not path.exists():
        return None
    rows = load_rows([path])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))

    arch_color = {"A100": "tab:blue", "H100": "tab:red", "RTX4090": "tab:green"}
    for gpu in ("A100", "H100", "RTX4090"):
        for kernel, ls in (("rmsnorm_fwd", "-"), ("rmsnorm_bwd_dx", "--")):
            sub = [r for r in rows
                   if r["gpu"] == gpu and r["kernel"] == kernel and r["dtype"] == "bf16"]
            if not sub:
                continue
            by_d = {}
            for r in sub:
                d = int(r["shape"].split("=")[1])
                # best (highest occupancy, then lowest registers) config per D
                cur = by_d.get(d)
                if cur is None or (float(r["occupancy"]), -int(r["regs"])) > (
                        float(cur["occupancy"]), -int(cur["regs"])):
                    by_d[d] = r
            ds = sorted(by_d)
            ax1.plot(ds, [int(by_d[d]["regs"]) for d in ds], ls, marker="o", ms=4,
                     color=arch_color[gpu], label=f"{gpu} {kernel}")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks([512, 1024, 2048, 4096, 8192])
    ax1.set_xticklabels(["512", "1024", "2048", "4096", "8192"])
    ax1.set_xlabel("head dim D")
    ax1.set_ylabel("registers per thread (ptxas)")
    ax1.set_title("RMSNorm register pressure, best config per D\n"
                  "no spills at any point; 64K regs/SM")
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=7, ncol=2)

    variants = []
    for kernel in ("rope_fwd", "fused_fwd", "fused_bwd_dx"):
        for layout in ("interleaved", "split_half"):
            for otf in ("0", "1"):
                variants.append((kernel, layout, otf))
    width = 0.26
    for gi, gpu in enumerate(("A100", "H100", "RTX4090")):
        vals, labels = [], []
        for kernel, layout, otf in variants:
            sub = [r for r in rows if r["gpu"] == gpu and r["kernel"] == kernel
                   and r["shape"] == "D=2048" and r["layout"] == layout
                   and r["on_the_fly"] == otf and r["dtype"] == "bf16"]
            vals.append(float(sub[0]["occupancy"]) if sub else 0.0)
            labels.append(f"{kernel.replace('_fwd','')}/{layout[:3]}/{'otf' if otf=='1' else 'tab'}")
        xs = [i + (gi - 1) * width for i in range(len(variants))]
        ax2.bar(xs, vals, width, color=arch_color[gpu], label=gpu)
    ax2.set_xticks(range(len(variants)))
    ax2.set_xticklabels(labels, rotation=90, fontsize=6)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("occupancy (%)")
    ax2.set_title("D=2048 bf16: occupancy by layout / cos-sin mode")
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(fontsize=8)

    fig.suptitle("Measured by ptxas at compile time — not a timing result", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "static_occupancy.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"wrote {out}")
    return out


def plot_measured(rows, gpu_key):
    pts = [r for r in rows if r.get("impl") == "triton" and float(r.get("bytes", 0)) > 0]
    if not pts:
        return None
    spec = GPUS.get(gpu_key)
    if spec is None:
        return None
    fig, ax = plt.subplots(figsize=(8.6, 6.2))
    xs = [10 ** (i / 40) for i in range(-40, 161)]
    ax.plot(xs, roofline_y(xs, spec), color="black", lw=2, label="roofline (bf16)")
    ridge = spec["dense_bf16"] / spec["bw"]
    ax.axvline(ridge, color="tab:red", ls=":", label=f"ridge {ridge:.1f} FLOP/B")

    by_op = defaultdict(list)
    for r in pts:
        by_op[r["op"]].append(r)
    for op, rs in sorted(by_op.items()):
        x = [float(r["intensity"]) for r in rs]
        y = [float(r["tflops"]) for r in rs]
        ax.scatter(x, y, s=26, alpha=0.8, label=f"{op} (n={len(rs)})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.1, 1000)
    ax.set_ylim(0.02, spec["dense_bf16"] / 1e12 * 2.5)
    ax.set_xlabel("Arithmetic intensity (FLOP/byte)")
    ax.set_ylabel("Measured FLOP/s (TFLOP/s)")
    ax.set_title(f"{pts[0].get('device_name', gpu_key)} — measured Triton kernels")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"roofline_{gpu_key.replace(' ', '_')}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"wrote {path}")
    return path


def plot_speedups(rows, gpu_key):
    groups = defaultdict(dict)
    for r in rows:
        if r.get("impl") not in ("triton", "native", "eager", "inductor"):
            continue
        k = (r["op"], r["dtype"], r["layout"], r["on_the_fly"], r["B"], r["T"], r["H"], r["D"])
        groups[k][r["impl"]] = float(r["median_ms"])
    if not groups:
        return
    labels, vs_native, vs_inductor = [], [], []
    for k, d in groups.items():
        if "triton" not in d:
            continue
        labels.append(f"{k[0]}\n{k[1]} D={k[7]}")
        vs_native.append(d["native"] / d["triton"] if "native" in d else 0.0)
        vs_inductor.append(d["inductor"] / d["triton"] if "inductor" in d else 0.0)
    if not labels:
        return
    fig, ax = plt.subplots(figsize=(max(8, 0.45 * len(labels)), 4.6))
    idx = range(len(labels))
    w = 0.4
    ax.bar([i - w / 2 for i in idx], vs_native, w, label="vs native ATen")
    ax.bar([i + w / 2 for i in idx], vs_inductor, w, label="vs torch.compile")
    ax.axhline(1.0, color="black", lw=1)
    ax.set_xticks(list(idx))
    ax.set_xticklabels(labels, rotation=90, fontsize=6)
    ax.set_ylabel("speedup (baseline / Triton)")
    ax.set_title(f"{gpu_key}: >1 means Triton faster")
    ax.legend()
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"speedup_{gpu_key.replace(' ', '_')}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="*", default=None)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    plot_static()
    paths = args.csv or sorted(glob.glob(str(RESULTS / "bench_*.csv")))
    if not paths:
        print("no bench_*.csv found; writing analytic roofline model only")
        plot_model()
        return
    rows = load_rows(paths)
    keys = sorted({r["gpu"] for r in rows if r.get("gpu")})
    for key in keys:
        sub = [r for r in rows if r.get("gpu") == key]
        plot_measured(sub, key)
        plot_speedups(sub, key)


if __name__ == "__main__":
    main()
