"""Move and Replicate with replayed Qwen3-30B-A3B routing, relative to no balancing,
on the GPU counts in SHOW_GPUS (2 and 4 by default).

Usage: python analysis/q5_eplb.py [results dir] [output name]
Defaults: results q5_eplb_2gpu_4gpu
Reads the prefill replays (results/replay_<trace>_prefill_<policy>_<GPUs>gpu_<job id>.csv).

Latency per step is the slowest GPU's total, then the median over the steps; each policy is
divided by no balancing with the same layer and token count. The line is the mean over the
three replayed layers (least, median and most skewed; one seed), the band their range.
"""
import sys

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from q2_eplb import plot
from q5_replay import REPLAY_JOBS, TRACE, median_latency, read

LABELS = {"eplb-1.0": (0.35, 0.06)}
SHOW_GPUS = (2, 4)           # the GPU counts to plot, one panel each


def policy_ratios(results, gpus, job):
    """Mean, min and max over layers of each policy's latency over no balancing, per token count."""
    data = read(f"{results}/replay_{TRACE}_prefill_*_{gpus}gpu_{job}.csv")
    latency = median_latency(data, ["balance", "routing", "batch_size"])
    none = latency.xs("none", level="balance")
    ratio = (latency.drop(index="none", level="balance") / none).rename("ratio").reset_index()
    return ratio.groupby(["balance", "batch_size"]).ratio.agg(["mean", "min", "max"])


def main():
    results = sys.argv[1] if len(sys.argv) > 1 else "results"
    name = sys.argv[2] if len(sys.argv) > 2 else "q5_eplb_" + "_".join(f"{g}gpu" for g in SHOW_GPUS)

    fig, axes = plt.subplots(1, len(SHOW_GPUS), figsize=(3.6 * len(SHOW_GPUS), 2.6), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, gpus in zip(axes, SHOW_GPUS):
        ratio = policy_ratios(results, gpus, REPLAY_JOBS[gpus])
        print(f"{gpus} GPUs, replayed prefill routing, latency vs. no balancing (mean of layers)")
        print(ratio["mean"].unstack("balance").round(2).to_string(), end="\n\n")
        plot(ax, ratio, f"{gpus} GPUs, Qwen3-30B-A3B routing", positions=LABELS)
    axes[0].set_ylabel("Latency (× no balancing)")
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(f"{name}.{suffix}", dpi=900, bbox_inches="tight")
    print(f"saved {name}.png and {name}.pdf")


if __name__ == "__main__":
    main()
