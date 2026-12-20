"""Latency with skewed routing relative to uniform routing (alpha = 0), per token count,
for the 2-GPU and the 4-GPU sweep side by side.

Usage: python analysis/q1_skew.py [results dir] [output name]
Defaults: results q1_skew_2gpu_4gpu
Reads results/sweep_<GPUs>gpu_seed*_<job id>.csv for the jobs in JOBS. 

Latency per step is the slowest GPU's total; then the median over the 100 steps; then each
skewed run is divided by alpha = 0 with the same seed and batch; the line is the mean over
seeds and the band their range.
"""
import glob
import sys

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

results = sys.argv[1] if len(sys.argv) > 1 else "results"
name = sys.argv[2] if len(sys.argv) > 2 else "q1_skew_2gpu_4gpu"
JOBS = {2: "5211728", 4: "5211536"}  # GPUs: Slurm job of that sweep
MAX_BATCH = 65536            # the poster stops at 64K
HIGHLIGHT = 1.5              # the alpha whose extremes are annotated

INK, INK_2, GRID, ORANGE = "#0b0b0b", "#52514e", "#e5e4e0", "#eb6834"
STYLE = {0.5: ("#6da7ec", "s"), 1.0: ("#1c5cab", "^"), 1.5: (INK, "D")}
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "lines.linewidth": 1.5, "lines.markersize": 4, "pdf.fonttype": 42,
})


def skew_ratios(gpus, job):
    """Mean, min and max over seeds of latency relative to alpha = 0, per alpha and batch."""
    pattern = f"{results}/sweep_{gpus}gpu_seed*_{job}.csv"
    paths = sorted(glob.glob(pattern))
    if not paths:
        sys.exit(f"no files match {pattern}")
    data = pd.concat([pd.read_csv(p) for p in paths])
    data = data[data.batch_size <= MAX_BATCH]

    keys = ["seed", "alpha", "batch_size"]
    latency = data.groupby([*keys, "step"]).total_ms.max().groupby(keys).median().reset_index()
    uniform = latency[latency.alpha == 0].set_index(["seed", "batch_size"]).total_ms
    latency["ratio"] = latency.total_ms / uniform.loc[list(zip(latency.seed, latency.batch_size))].to_numpy()
    return latency[latency.alpha > 0].groupby(["alpha", "batch_size"]).ratio.agg(["mean", "min", "max"])


def plot(ax, ratio, gpus):
    ax.axhline(1, color=INK_2, linewidth=0.8)
    for alpha, (color, marker) in STYLE.items():
        r = ratio.loc[alpha]
        ax.fill_between(r.index, r["min"], r["max"], color=color, alpha=0.15, linewidth=0)
        ax.plot(r.index, r["mean"], color=color, marker=marker)
        ax.annotate(f"α = {alpha:g}", (r.index[-1], r["mean"].iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=7, color=INK)

    r = ratio.loc[HIGHLIGHT]["mean"]
    for batch, offset in ((r.idxmax(), (-45, 8)), (r.idxmin(), (50, -4))):
        value = r[batch]
        ax.annotate(f"{(value - 1) * 100:+.0f}%".replace("-", "−"), (batch, value), xytext=offset,
                    textcoords="offset points", va="center", color=ORANGE, fontsize=8,
                    arrowprops=dict(arrowstyle="->", color=ORANGE, linewidth=0.8))

    batches = sorted(ratio.index.get_level_values("batch_size").unique())
    ax.set_xscale("log", base=2)
    ax.set_xticks([b for b in batches if b in (1, 16, 256, 4096, 65536)])
    ax.set_xticklabels(["1", "16", "256", "4K", "64K"])
    ax.minorticks_off()
    ax.set_xlim(0.7, MAX_BATCH * 4)
    ax.text(0.02, 0.97, "slower", transform=ax.transAxes, va="top", fontsize=7, color=INK_2)
    ax.text(0.02, 0.03, "faster", transform=ax.transAxes, va="bottom", fontsize=7, color=INK_2)
    ax.set_title(f"{gpus} GPUs", fontsize=9, color=INK)
    ax.set_xlabel("Token Count")


fig, axes = plt.subplots(1, len(JOBS), figsize=(8.4, 2.8), sharey=True)
for ax, (gpus, job) in zip(axes, JOBS.items()):
    ratio = skew_ratios(gpus, job)
    print(f"{gpus} GPUs, latency vs. alpha = 0 (mean of seeds)")
    print(ratio["mean"].unstack("alpha").round(2).to_string(), end="\n\n")
    plot(ax, ratio, gpus)
axes[0].set_ylabel("Latency vs. uniform routing (α = 0)")
fig.tight_layout()
for suffix in ("png", "pdf"):
    fig.savefig(f"{name}.{suffix}", dpi=900, bbox_inches="tight")
print(f"saved {name}.png and {name}.pdf")
