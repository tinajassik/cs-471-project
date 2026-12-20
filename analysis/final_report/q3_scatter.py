"""Which load measure predicts latency.

Usage: python analysis/q3_scatter.py [results dir] [output name]
Defaults: results q3_scatter
Reads the 4-GPU EPLB sweep (results/eplb_4gpu_<policy>_seed*_<job id>.csv).

Each point is one configuration (policy, alpha, seed) at one token count: latency per step is the
slowest GPU's total and the median over the steps; the load measures are their medians too. Rows
are two token counts (ROWS); columns are the two load measures, with their R² (and the fitted line where R² >= SHOW_FIT).
"""
import glob
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

JOB = "5211834"              # the 4-GPU EPLB sweep, one CPU thread per process
ROWS = (16, 65536)           # token counts to show: one launch-bound, one compute-bound

INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e5e4e0"
POLICIES = {"none": ("No balancing", INK_2), "eplb-1.0": ("Move (EPLB 1.0×)", "#2f6eb5"),
            "eplb-1.5": ("Replicate (EPLB 1.5×)", "#c8601c")}
MARKERS = {1.0: "o", 1.5: "D"}
SHOW_FIT = 0.9               # draw the fitted line only from this R²
MEASURES = {"max_activated_per_gpu": "Max active experts on one GPU",
            "max_tokens_per_gpu": "Max token assignments on one GPU"}
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "pdf.fonttype": 42,
})


def configurations(results):
    """One row per (policy, seed, alpha, token count): medians over steps of latency and both measures."""
    pattern = f"{results}/eplb_4gpu_*_seed*_{JOB}.csv"
    paths = sorted(glob.glob(pattern))
    if not paths:
        sys.exit(f"no files match {pattern}")
    data = pd.concat([pd.read_csv(p) for p in paths])
    keys = ["balance", "seed", "alpha", "batch_size"]
    # The max measures are the same on every rank, so any rank's value will do.
    steps = data.groupby([*keys, "step"]).agg(latency=("total_ms", "max"),
                                              **{m: (m, "first") for m in MEASURES})
    return steps.groupby(keys).median().reset_index()


def r_squared(x, y):
    return float("nan") if x.std() == 0 or y.std() == 0 else float(np.corrcoef(x, y)[0, 1] ** 2)


def tokens_label(value, _):
    """Token counts in the title: powers of two, so 65536 is 64K."""
    return f"{value / 1024:g}K" if value >= 1024 else f"{value:g}"


def thousands_label(value, _):
    """Axis ticks at round decimal values, such as 80000 as 80K."""
    return f"{value / 1000:g}K" if value >= 1000 else f"{value:g}"


def main():
    results = sys.argv[1] if len(sys.argv) > 1 else "results"
    name = sys.argv[2] if len(sys.argv) > 2 else "q3_scatter"
    configs = configurations(results)

    print("R² of latency on each measure, per token count (4 GPUs, 18 configurations each)")
    for batch, group in configs.groupby("batch_size"):
        print(f"{batch:>7} " + "  ".join(f"{m}={r_squared(group[m], group.latency):.3f}" for m in MEASURES))

    fig, axes = plt.subplots(len(ROWS), len(MEASURES), figsize=(6.4, 4.8))
    for row, batch in zip(axes, ROWS):
        group = configs[configs.batch_size == batch]
        if group.empty:
            sys.exit(f"no configurations with {batch} tokens")
        for ax, (measure, label) in zip(row, MEASURES.items()):
            for (policy, alpha), points in group.groupby(["balance", "alpha"]):
                ax.scatter(points[measure], points.latency, color=POLICIES[policy][1], marker=MARKERS[alpha],
                           s=24, edgecolor="white", linewidth=0.4, zorder=3)
            fit = r_squared(group[measure], group.latency)
            # A line through a weak fit only joins clusters, and its slope would look like a finding.
            if fit >= SHOW_FIT:
                slope, intercept = np.polyfit(group[measure], group.latency, 1)
                xs = np.array([group[measure].min(), group[measure].max()])
                ax.plot(xs, slope * xs + intercept, color=INK_2, linewidth=0.8, linestyle="--", zorder=2)
            ax.set_title(f"{tokens_label(batch, None)} tokens:  R² = {fit:.2f}", fontsize=8, color=INK,
                         loc="left", weight="bold" if fit > 0.9 else "normal")
            ax.set_xlabel(label)
            if measure == "max_tokens_per_gpu":
                ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(thousands_label))
            # Leave room above and below the points, so nothing touches the frame.
            low, high = group.latency.min(), group.latency.max()
            ax.set_ylim(low - 0.08 * (high - low), high + 0.08 * (high - low))
        row[0].set_ylabel("Latency (ms)")

    handles = [Line2D([], [], color=color, marker="s", linestyle="", label=label) for label, color in POLICIES.values()]
    handles += [Line2D([], [], color=INK_2, marker=marker, linestyle="", label=f"α = {alpha:g}")
                for alpha, marker in MARKERS.items()]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, 1.0), handletextpad=0.2, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=1.5)
    for suffix in ("png", "pdf"):
        fig.savefig(f"{name}.{suffix}", dpi=900, bbox_inches="tight")
    print(f"saved {name}.png and {name}.pdf")


if __name__ == "__main__":
    main()
