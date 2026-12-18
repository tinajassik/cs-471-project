"""EPLB latency relative to no balancing, per token count, on 2 and 4 GPUs side by side.

Usage: python analysis/q2_eplb.py [results dir] [output name] [alpha]
Defaults: results q2_eplb_2gpu_4gpu 1.5
Reads the EPLB sweeps of the jobs in JOBS (results/eplb_[4gpu_]<policy>_seed*_<job id>.csv).

Latency per step is the slowest GPU's total; then the median over the 100 steps; then each
policy is divided by no balancing with the same seed, alpha and token count; the line is the
mean over seeds and the band their range.
"""
import glob
import sys

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

JOBS = {2: ("eplb_", "4843169"), 4: ("eplb_4gpu_", "5211834")}  # GPUs: (file prefix, Slurm job)
MAX_BATCH = 65536           

INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e5e4e0"
# policy: (label, colour, marker, label position in axes coordinates)
STYLE = {
    "eplb-1.5": ("Replicate (EPLB 1.5×)", "#c8601c", "^", (0.52, 0.93)),
    "eplb-1.0": ("Move (EPLB 1.0×)", "#2f6eb5", "s", (0.33, 0.16)),
}
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "lines.linewidth": 1.5, "lines.markersize": 4, "pdf.fonttype": 42,
})


def policy_ratios(results, gpus, prefix, job, alpha, max_batch=MAX_BATCH):
    """Mean, min and max over seeds of latency relative to no balancing, per policy and token count."""
    pattern = f"{results}/{prefix}*_seed*_{job}.csv"
    paths = sorted(glob.glob(pattern))
    if not paths:
        sys.exit(f"no files match {pattern}")
    data = pd.concat([pd.read_csv(p) for p in paths])
    data = data[(data.alpha == alpha) & (data.batch_size <= max_batch)]
    if data.empty:
        sys.exit(f"{gpus} GPUs: no rows with alpha = {alpha}")

    keys = ["balance", "seed", "batch_size"]
    latency = data.groupby([*keys, "step"]).total_ms.max().groupby(keys).median().reset_index()
    base = latency[latency.balance == "none"].set_index(["seed", "batch_size"]).total_ms
    latency["ratio"] = latency.total_ms / base.loc[list(zip(latency.seed, latency.batch_size))].to_numpy()
    return latency[latency.balance != "none"].groupby(["balance", "batch_size"]).ratio.agg(["mean", "min", "max"])


def token_axis(ax, batches):
    """Log axis with ticks at 1, 16, 256, 4K, 64K and, if present, 128K."""
    ticks = [b for b in batches if b in (1, 16, 256, 4096, 65536, 131072)]
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{b // 1024}K" if b >= 1024 else str(b) for b in ticks])
    ax.minorticks_off()


def plot(ax, ratio, title, positions=None):
    """positions overrides STYLE's label positions (axes coordinates), per policy."""
    ax.axhline(1, color=INK_2, linewidth=0.8)
    for policy, (label, color, marker, position) in STYLE.items():
        position = (positions or {}).get(policy, position)
        r = ratio.loc[policy]
        ax.fill_between(r.index, r["min"], r["max"], color=color, alpha=0.15, linewidth=0)
        ax.plot(r.index, r["mean"], color=color, marker=marker)
        ax.text(*position, label, transform=ax.transAxes, color=color, fontsize=8, ha="center", va="center")

    batches = sorted(ratio.index.get_level_values("batch_size").unique())
    token_axis(ax, batches)
    ax.set_title(title, fontsize=9, color=INK)
    ax.set_xlabel("Token Count")


def main():
    results = sys.argv[1] if len(sys.argv) > 1 else "results"
    name = sys.argv[2] if len(sys.argv) > 2 else "q2_eplb_2gpu_4gpu"
    alpha = float(sys.argv[3]) if len(sys.argv) > 3 else 1.5

    fig, axes = plt.subplots(1, len(JOBS), figsize=(7.0, 2.6), sharey=True)
    for ax, (gpus, (prefix, job)) in zip(axes, JOBS.items()):
        ratio = policy_ratios(results, gpus, prefix, job, alpha)
        print(f"{gpus} GPUs, alpha = {alpha:g}, latency vs. no balancing (mean of seeds)")
        print(ratio["mean"].unstack("balance").round(2).to_string(), end="\n\n")
        plot(ax, ratio, f"{gpus} GPUs, α = {alpha:g}")
    axes[0].set_ylabel("Latency (× no balancing)")
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(f"{name}.{suffix}", dpi=900, bbox_inches="tight")
    print(f"saved {name}.png and {name}.pdf")


if __name__ == "__main__":
    main()
