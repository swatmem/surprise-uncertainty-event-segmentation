"""Median-split lag-CRP (original Fig 7 style), restricted to events with >= MIN_N incoming transitions."""
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "fig7_continuous_pc"))
import fig7_continuous_pc as f

OUT = os.path.join(HERE, "plots", "fig7_median_split_filter")
R = 10
COLORS = {"PC1": "#66c2a5", "PC2": "#fc8d62", "PC3": "#8da0cb"}
scores = f.load_scores()


def curves(k, filt):
    """Per-participant normalized lag distributions (bins <-R, -R..R, >R; lag 0 dropped) for Low and High destinations."""
    low, high = [], []
    for story in f.ALL_STORIES:
        z = scores[story][:, k]
        trans = f.transitions(story)
        into = np.zeros(len(z))
        for _, _, b in trans:
            np.add.at(into, b, 1)
        ok = into >= f.MIN_N if filt else np.ones(len(z), bool)
        med = np.median(z[ok])
        for _, a, b in trans:
            m = ok[b]
            lag = np.clip(b[m] - a[m], -R - 1, R + 1) + R + 1
            for out, sel in ((low, z[b[m]] <= med), (high, z[b[m]] > med)):
                h = np.bincount(lag[sel], minlength=2 * R + 3).astype(float)
                out.append(h / h.sum() if h.sum() else np.full(len(h), np.nan))
    return np.array(low)[:, 1:-1], np.array(high)[:, 1:-1]


fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
for c, pc in enumerate(f.PCS):
    ax = axes[c]
    low, high = curves(c, filt=True)
    gap = {}
    for d, name, ls in ((low, "Low", "-"), (high, "High", "--")):
        m = np.nanmean(d, 0)
        se = np.nanstd(d, 0, ddof=1) / np.sqrt((~np.isnan(d)).sum(0))
        gap[name] = m[R + 1]
        for seg in (slice(0, R), slice(R + 1, 2 * R + 1)):
            x = np.arange(-R, R + 1)[seg]
            ax.plot(x, m[seg], ls, color=COLORS[pc], label=name if seg.start == 0 else None)
            ax.fill_between(x, (m - se)[seg], (m + se)[seg], color=COLORS[pc], alpha=.3, lw=0)
    ax.set_ylim(-.005, .3); ax.set_yticks([0, .1, .2, .3]); ax.set_xticks([-10, -5, 0, 5, 10])
    ax.set_title(pc)
    ax.set_xlabel("Relative Event Number (Lag)")
    ax.set_ylabel("Conditional Recall Probability")
    ax.legend()
    print(f"{pc}: lag+1 gap (Low - High) = {gap['Low'] - gap['High']:.4f}")
fig.tight_layout()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}.{ext}", dpi=130)
print(OUT)
