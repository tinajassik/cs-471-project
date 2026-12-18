"""Replayed Qwen3-30B-A3B routing relative to uniform routing, next to the strongest synthetic skew.

Usage: python analysis/q5_replay.py [results dir] [output name]
Defaults: results q5_replay
Reads the replay sweeps (results/replay_<trace>_*_<GPUs>gpu_<job id>.csv) and, for the synthetic
reference, the Q1 sweeps (results/sweep_<GPUs>gpu_seed*_<job id>.csv). 

Both are without load balancing, and each is divided by uniform routing at its own expert shape:
the replay by uniform routing at Qwen3-30B-A3B's shape (128 experts, top-8), the synthetic curve
by alpha = 0 at Qwen1.5-MoE's (60 experts, top-4). Latency per step is the slowest GPU's total,
then the median over the steps. The real line is the mean of the three replayed prefill layers
(least, median and most skewed; one seed), its band their range; the synthetic line is the mean
of three seeds, its band their range.
"""
import glob
import sys

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TRACE = "trace_qwen3-30b-a3b_4873106"
REPLAY_JOBS = {2: "4873107", 4: "4873108"}     # GPUs: replay job
SYNTHETIC_JOBS = {2: "5211728", 4: "5211536"}  # GPUs: Q1 sweep
SYNTHETIC_ALPHA = 1.5
MAX_BATCH = 65536

INK, INK_2, GRID, ORANGE = "#0b0b0b", "#52514e", "#e5e4e0", "#eb6834"
REAL = ("Qwen3-30B-A3B routing", "#2f6eb5", "o")
SYNTHETIC = (f"Synthetic α = {SYNTHETIC_ALPHA:g}", INK, "D")
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "lines.linewidth": 1.5, "lines.markersize": 4, "pdf.fonttype": 42,
})


def read(pattern):
    paths = sorted(glob.glob(pattern))
    if not paths:
        sys.exit(f"no files match {pattern}")
    data = pd.concat([pd.read_csv(p) for p in paths])
    return data[data.batch_size <= MAX_BATCH]


def median_latency(data, keys):
    """Slowest GPU's total per step, then the median over steps."""
    return data.groupby([*keys, "step"]).total_ms.max().groupby(keys).median()


def replay_ratios(results, gpus, job):
    """Mean, min and max over the replayed prefill layers of latency over uniform routing, per token count."""
    data = read(f"{results}/replay_{TRACE}_*_{gpus}gpu_{job}.csv")
    # Uniform routing (zipf, alpha 0) and the prefill replays, all without balancing.
    data = data[(data.balance == "none") & ((data.routing == "zipf") | data.routing.str.startswith("trace-prefill"))]
    latency = median_latency(data, ["routing", "batch_size"]).unstack("routing")
    ratio = latency.drop(columns="zipf").div(latency["zipf"], axis=0).dropna(how="all")
    return pd.DataFrame({"mean": ratio.mean(axis=1), "min": ratio.min(axis=1), "max": ratio.max(axis=1)})


def synthetic_ratio(results, gpus, job):
    """Mean, min and max over seeds of alpha = SYNTHETIC_ALPHA over alpha = 0, per token count."""
    latency = median_latency(read(f"{results}/sweep_{gpus}gpu_seed*_{job}.csv"), ["seed", "alpha", "batch_size"])
    ratio = latency.xs(SYNTHETIC_ALPHA, level="alpha") / latency.xs(0.0, level="alpha")
    return ratio.groupby("batch_size").agg(["mean", "min", "max"])


def plot(ax, real, synthetic, gpus):
    ax.axhline(1, color=INK_2, linewidth=0.8)
    for (label, color, marker), r in ((SYNTHETIC, synthetic), (REAL, real)):
        ax.fill_between(r.index, r["min"], r["max"], color=color, alpha=0.15, linewidth=0)
        ax.plot(r.index, r["mean"], color=color, marker=marker)
        ax.annotate(label, (r.index[-1], r["mean"].iloc[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=7, color=color)
    # Mark the real routing's extremes, as Figure 1 does for alpha = 1.5.
    r = real["mean"]
    for batch, offset in ((r.idxmax(), (0, 10)), (r.idxmin(), (40, -6))):
        ax.annotate(f"{(r[batch] - 1) * 100:+.0f}%".replace("-", "−"), (batch, r[batch]), xytext=offset,
                    textcoords="offset points", ha="center", va="center", color=ORANGE, fontsize=8,
                    arrowprops=dict(arrowstyle="->", color=ORANGE, linewidth=0.8) if offset[0] else None)
    batches = sorted(set(real.index) | set(synthetic.index))
    ticks = [b for b in batches if b in (1, 16, 256, 4096, 65536)]
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{b // 1024}K" if b >= 1024 else str(b) for b in ticks])
    ax.minorticks_off()
    ax.set_xlim(0.7, MAX_BATCH * 12)
    ax.text(0.02, 0.97, "slower", transform=ax.transAxes, va="top", fontsize=7, color=INK_2)
    ax.text(0.02, 0.03, "faster", transform=ax.transAxes, va="bottom", fontsize=7, color=INK_2)
    ax.set_title(f"{gpus} GPUs", fontsize=9, color=INK)
    ax.set_xlabel("Token Count")


def main():
    results = sys.argv[1] if len(sys.argv) > 1 else "results"
    name = sys.argv[2] if len(sys.argv) > 2 else "q5_replay"

    fig, axes = plt.subplots(1, len(REPLAY_JOBS), figsize=(8.4, 2.8), sharey=True)
    for ax, gpus in zip(axes, REPLAY_JOBS):
        real = replay_ratios(results, gpus, REPLAY_JOBS[gpus])
        synthetic = synthetic_ratio(results, gpus, SYNTHETIC_JOBS[gpus])
        print(f"{gpus} GPUs, no balancing, latency vs. uniform routing at the same shape")
        print(pd.concat({"real": real, f"synthetic a={SYNTHETIC_ALPHA:g}": synthetic}, axis=1).round(2).to_string(),
              end="\n\n")
        plot(ax, real, synthetic, gpus)
    axes[0].set_ylabel("Latency vs. uniform routing")
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(f"{name}.{suffix}", dpi=900, bbox_inches="tight")
    print(f"saved {name}.png and {name}.pdf")


if __name__ == "__main__":
    main()
