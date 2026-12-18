"""How the placement of hot experts affects latency, and why, on 4 GPUs.

Usage: python analysis/q4_placement.py [results dir] [output name] [alpha]
Defaults: results q4_placement 1.5
Reads results/q4_4gpu_<placement>_seed*_<job id>.csv. 

Left: latency relative to spread-hot with the same seed and token count, per token count up to MAX_BATCH.
Right: the busiest GPU's share of token assignments at BAR_TOKENS (gpu_imbalance / GPUs), mean
over seeds with their range, and each placement's latency relative to spread-hot above its bar.
"""
import glob
import sys

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

GPUS = 4
JOB = "5215057"              # the 4-GPU placement sweep
BAR_TOKENS = 65536           # token count of the right panel
MAX_BATCH = 65536            
REFERENCE = "spread-hot"

INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e5e4e0"
# placement: (label, colour, marker); colours match the other figures (contiguous = no balancing, EPLB = Move)
PLACEMENTS = {
    "concentrated-hot": ("Concentrated hot", "#b5179e", "v"),
    "none": ("Contiguous", INK_2, "o"),
    "spread-hot": ("Spread hot", INK, "D"),
    "eplb-1.0": ("EPLB 1.0×", "#2f6eb5", "s"),
}
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "lines.linewidth": 1.5, "lines.markersize": 4, "pdf.fonttype": 42,
})


def per_seed(results, alpha):
    """One row per (placement, seed, token count): median latency and busiest-GPU share, plus latency vs. reference."""
    pattern = f"{results}/q4_{GPUS}gpu_*_seed*_{JOB}.csv"
    paths = sorted(glob.glob(pattern))
    if not paths:
        sys.exit(f"no files match {pattern}")
    data = pd.concat([pd.read_csv(p) for p in paths])
    data = data[(data.alpha == alpha) & (data.batch_size <= MAX_BATCH)]
    if data.empty:
        sys.exit(f"no rows with alpha = {alpha}")
    keys = ["balance", "seed", "batch_size"]
    # gpu_imbalance is the same on every rank, so any rank's value will do.
    table = (data.groupby([*keys, "step"]).agg(latency=("total_ms", "max"), imbalance=("gpu_imbalance", "first"))
             .groupby(keys).median().reset_index())
    table["share"] = 100 * table.imbalance / GPUS
    reference = table[table.balance == REFERENCE].set_index(["seed", "batch_size"]).latency
    table["ratio"] = table.latency / reference.loc[list(zip(table.seed, table.batch_size))].to_numpy()
    return table


def token_label(value):
    return f"{value // 1024}K" if value >= 1024 else str(value)


def latency_panel(ax, table):
    # The reference line stops at the last token count, so it doesn't run through its label.
    ax.plot([0.7, table.batch_size.max()], [1, 1], color=INK, linewidth=0.8)
    for placement, (label, color, marker) in PLACEMENTS.items():
        if placement == REFERENCE:
            continue
        r = table[table.balance == placement].groupby("batch_size").ratio.agg(["mean", "min", "max"])
        ax.fill_between(r.index, r["min"], r["max"], color=color, alpha=0.15, linewidth=0)
        ax.plot(r.index, r["mean"], color=color, marker=marker)
        ax.annotate(label, (r.index[-1], r["mean"].iloc[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=7, color=color)
    last = table.batch_size.max()
    ax.annotate(PLACEMENTS[REFERENCE][0], (last, 1.0), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=7, color=INK)

    batches = sorted(table.batch_size.unique())
    ticks = [b for b in batches if b in (1, 16, 256, 4096, 65536)]
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks)
    ax.set_xticklabels([token_label(b) for b in ticks])
    ax.minorticks_off()
    ax.set_xlim(0.7, batches[-1] * 8)
    ax.set_xlabel("Token Count")
    ax.set_ylabel(f"Latency (× {PLACEMENTS[REFERENCE][0].lower()})")


def share_panel(ax, table):
    rows = table[table.batch_size == BAR_TOKENS]
    if rows.empty:
        sys.exit(f"no rows with {BAR_TOKENS} tokens")
    stats = rows.groupby("balance").agg(share=("share", "mean"), low=("share", "min"), high=("share", "max"),
                                        ratio=("ratio", "mean"))
    order = [p for p in PLACEMENTS if p in stats.index]
    stats = stats.loc[order]
    xs = range(len(order))
    ax.bar(xs, stats.share, color=[PLACEMENTS[p][1] for p in order], width=0.65, zorder=2)
    ax.errorbar(xs, stats.share, yerr=[stats.share - stats.low, stats.high - stats.share], fmt="none",
                ecolor=INK, elinewidth=0.8, capsize=2, zorder=3)
    # Share inside the bar, latency relative to the reference above it.
    for x, (share, high, ratio) in enumerate(zip(stats.share, stats.high, stats.ratio)):
        ax.text(x, share - 2, f"{share:.0f}%", ha="center", va="top", fontsize=7, color="white", weight="bold")
        ax.text(x, high + 2, f"{ratio:.2f}×", ha="center", va="bottom", fontsize=7, color=INK)
    fair = 100 / GPUS
    ax.axhline(fair, color=INK_2, linewidth=0.8, linestyle="--", zorder=1, label=f"Fair share ({fair:.0f}%)")
    ax.legend(loc="upper right", frameon=False, fontsize=7)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([PLACEMENTS[p][0].replace(" ", "\n", 1) for p in order], fontsize=6.5)
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Busiest GPU's share\nof assignments (%)")
    ax.set_title(f"At {token_label(BAR_TOKENS)} tokens; above bars: latency × {PLACEMENTS[REFERENCE][0].lower()}",
                 fontsize=7, color=INK)


def main():
    results = sys.argv[1] if len(sys.argv) > 1 else "results"
    name = sys.argv[2] if len(sys.argv) > 2 else "q4_placement"
    alpha = float(sys.argv[3]) if len(sys.argv) > 3 else 1.5
    table = per_seed(results, alpha)

    print(f"{GPUS} GPUs, alpha = {alpha:g}: latency vs. {REFERENCE} (mean of seeds)")
    print(table.groupby(["batch_size", "balance"]).ratio.mean().unstack().round(2).to_string(), end="\n\n")
    print("Busiest GPU's share of assignments (%, mean of seeds)")
    print(table.groupby(["batch_size", "balance"]).share.mean().unstack().round(1).to_string())

    fig, (left, right) = plt.subplots(1, 2, figsize=(7.6, 2.9), gridspec_kw={"width_ratios": [1.5, 1.1]})
    latency_panel(left, table)
    share_panel(right, table)
    fig.suptitle(f"{GPUS} GPUs, α = {alpha:g}", fontsize=9, color=INK)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(f"{name}.{suffix}", dpi=900, bbox_inches="tight")
    print(f"saved {name}.png and {name}.pdf")


if __name__ == "__main__":
    main()
