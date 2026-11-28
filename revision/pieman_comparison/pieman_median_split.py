"""Median-split lag-CRP (Fig 7 style) on Pieman, next to GPredicT (free + serial pooled).

Same inputs as pieman_continuous_pc.py (Pieman PCs on GPredicT's PC axes, Raccah recalls matched to the
Pieman BPP events) and the same event filter: destination events with fewer than MIN_N incoming transitions
are dropped. Within each story the kept events are split at the median of one PC, and each recall's
transitions (lag 0 dropped) are tallied by lag separately for Low and High destination events and normalized
(as fig7_median_split_filter.py). Curves are the mean +- SE across recalls.

Test at lag +-1, as in fig7_continuous_pc: the Low - High difference in P(lag), averaged across recalls (gap),
against the mean of the random-pair null (each recall's transitions replaced by random ordered pairs of distinct
events, destination drawn from the kept events; N_DRAW draws), counting both the gap's SE across recalls and
the null's SD: z = (gap - null mean) / sqrt(SE^2 + null SD^2), two-sided normal p, Bonferroni x6 over PC x lag
within each dataset.

Output: plots/pieman_median_split.png and .pdf
Run from the GPredicT root.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

import pieman_continuous_pc as P
from common import FIG_DIR

F = P.F
R = 10  # lags shown: -R..R, with <-R and >R kept in the normalization
N_DRAW = F.N_DRAW
SEED = 0
COLORS = {"PC1": "#66c2a5", "PC2": "#fc8d62", "PC3": "#8da0cb"}


def prep(scores: dict, trans_fn, stories: list) -> list:
    """Per story: (z, n_events, kept events, [(sources, destinations) per recall, kept destinations only])."""
    out = []
    for story in stories:
        z = scores[story]
        n = len(z)
        trans = trans_fn(story)
        into = np.zeros(n)
        for _, _, b in trans:
            np.add.at(into, b, 1)
        kept = np.flatnonzero(into >= F.MIN_N)
        recalls = [(a[np.isin(b, kept)], b[np.isin(b, kept)]) for _, a, b in trans]
        out.append((z, n, kept, [(a, b) for a, b in recalls if len(b)]))
    return out


def curves(data: list, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-recall normalized lag distributions (-R..R) for Low and High destinations; NaN if a group is empty."""
    low, high = [], []
    for z, _, kept, recalls in data:
        is_high = z[:, k] > np.median(z[kept, k])
        for a, b in recalls:
            lag = np.clip(b - a, -R - 1, R + 1) + R + 1
            for out, sel in ((low, ~is_high[b]), (high, is_high[b])):
                h = np.bincount(lag[sel], minlength=2 * R + 3).astype(float)
                out.append(h / h.sum() if h.sum() else np.full(len(h), np.nan))
    return np.array(low)[:, 1:-1], np.array(high)[:, 1:-1]


def gaps(data: list, k: int, rng=None) -> np.ndarray:
    """Per recall, P(lag | Low) - P(lag | High) at NEAR_LAGS: recalls x 1 x lags, or recalls x N_DRAW x lags
    for random-pair draws with rng. NaN where a recall has no Low or no High destinations."""
    per = []
    for z, n, kept, recalls in data:
        is_high = z[:, k] > np.median(z[kept, k])
        for a, b in recalls:
            if rng is None:
                A, B = a[None], b[None]
            else:
                B = rng.choice(kept, (N_DRAW, len(b)))
                A = (B + rng.integers(1, n, B.shape)) % n  # uniform source != destination
            lag, h = B - A, is_high[B]
            n_low, n_high = (~h).sum(1), h.sum(1)
            per.append(np.stack([
                ((lag == l) & ~h).sum(1) / np.where(n_low > 0, n_low, np.nan)
                - ((lag == l) & h).sum(1) / np.where(n_high > 0, n_high, np.nan)
                for l in F.NEAR_LAGS], -1))
    return np.stack(per)


def main():
    gp_trans = {s: F.transitions(s) for s in F.ALL_STORIES}
    pz, ptrans = P.pieman_inputs()
    datasets = {
        "GPredicT (free + serial pooled)": prep(F.load_scores(), gp_trans.get, F.ALL_STORIES),
        "Pieman": prep({"PieMan": pz}, lambda story: ptrans, ["PieMan"]),
    }
    rng = np.random.default_rng(SEED)
    n_tests = F.N_TESTS
    x = np.arange(-R, R + 1)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.6), sharex=True, sharey=True)
    for r, (name, data) in enumerate(datasets.items()):
        n_rec = sum(len(recalls) for *_, recalls in data)
        print(f"\n{name} (n = {n_rec} recalls): Low - High P(lag)")
        for c, pc in enumerate(F.PCS):
            ax = axes[r, c]
            for d, label, ls in zip(curves(data, c), ("Low", "High"), ("-", "--")):
                m = np.nanmean(d, 0)
                se = np.nanstd(d, 0, ddof=1) / np.sqrt((~np.isnan(d)).sum(0))
                for seg in (slice(0, R), slice(R + 1, 2 * R + 1)):  # no lag 0
                    ax.plot(x[seg], m[seg], ls, color=COLORS[pc], lw=1.6, label=label if seg.start == 0 else None)
                    ax.fill_between(x[seg], (m - se)[seg], (m + se)[seg], color=COLORS[pc], alpha=.25, lw=0)
            per = gaps(data, c)[:, 0]                         # recalls x lags
            obs = np.nanmean(per, 0)
            se = np.nanstd(per, 0, ddof=1) / np.sqrt((~np.isnan(per)).sum(0))
            null = np.nanmean(gaps(data, c, rng), 0)           # draws x lags
            for j, lag in enumerate(F.NEAR_LAGS):
                nd = null[:, j]
                z = (obs[j] - nd.mean()) / np.hypot(se[j], nd.std(ddof=1))
                p_bonf = min(2 * stats.norm.sf(abs(z)) * n_tests, 1)
                p_text = "p<0.001" if p_bonf < .001 else f"p={p_bonf:.2g}"
                ax.text(lag * 1.4, .335, f"lag {lag:+d}: Δ={obs[j]:+.3f}\n{p_text}",
                        ha="right" if lag < 0 else "left", va="top", fontsize=8.5,
                        fontweight="bold" if p_bonf < .05 else "normal")
                print(f"  {pc} lag {lag:+d}: Δ = {obs[j]:+.4f} ± {se[j]:.4f} SE, null {nd.mean():+.4f} ± {nd.std(ddof=1):.4f} SD, "
                      f"z = {z:+.2f}, {p_text.replace('p', 'p_bonf ', 1)}")
            ax.set_ylim(-.005, .35)
            ax.set_xticks([-10, -5, -1, 1, 5, 10])
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_title(f"{name}: {pc}" + (f"  (n = {n_rec} recalls)" if c == 0 else ""), fontsize=11)
            if c == 0:
                ax.set_ylabel("Conditional recall probability")
            if r == 1:
                ax.set_xlabel("Lag (transition into destination event)")
            if r == 0:
                ax.legend(frameon=False, loc="center right", fontsize=9)
    fig.suptitle(f"Median split on the destination event's PC (within story), events with ≥ {F.MIN_N} incoming transitions\n"
                 f"Δ = Low − High at lag ±1; p: Δ vs random-pair null mean, z with SE across recalls and null SD, Bonferroni ×{n_tests};\n"
                 "bold = P < .05; "
                 "shading = ± SE across recalls", fontsize=11)
    fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"pieman_median_split.{ext}"), dpi=130)


if __name__ == "__main__":
    main()
