"""Figure 7 with a continuous PC predictor in place of the median split.

Same transition definition as calc_recall_lags_by_pems (Semantics/Preliminary/lag_analysis.py):
each participant's consecutive recalled events form transitions (consecutive repeats, i.e.
lag 0, dropped), and each transition is assigned to its destination event. Instead of
comparing P(lag = l) between High and Low destination events, we regress 1[lag = l] on the
destination event's PC score (z-scored within narrative).

Estimator (B): pooled within-participant slope,
    slope = sum_i sum_t xc * y / sum_i sum_t xc^2,
with x centered within participant i. This is OLS with participant fixed effects; each
participant is weighted by the spread of their destination PC scores. Error bars are SEs
clustered by participant.

Null: each participant's transitions are replaced by the same number of random ordered
pairs of distinct events from their narrative (destination drawn from the kept events),
and the same slope is computed over N_DRAW draws (the dashed 95% range in the plots).

Test: the observed slope against the null mean, counting both the slope's own uncertainty (cluster SE)
and the spread of the null (its SD over draws):
    z = (slope - null mean) / sqrt(SE^2 + null SD^2),  p = two-sided normal.
The null mean is the slope random transitions give over these events (not necessarily 0); the SE adds the
recall-to-recall variability that random transitions lack, so a slope whose error bar reaches well into
the null range is not called significant. Lag +-1 p-values are Bonferroni-corrected over PC x lag (x6)
within each condition; the all-lags plot shows uncorrected stars.

Two thresholds, applied identically to every dataset: destination events need >= MIN_N incoming
transitions, and a recall needs >= 3 transitions into those events to give a within-recall slope.

Destination events with fewer than MIN_N incoming transitions (pooled over participants and
both instructions) are excluded.

Inputs:
    revision/Fig5D_Alt.csv                          - narrative of each boundary event
    revision/Fig5D_Alt_PrincipalComponentSpace.csv  - PC scores, same row order
Outputs (this folder; figures in plots/ as .png and .pdf):
    results.csv              - slope, cluster SE, null p, Bonferroni p (lag +-1), null range per instruction x PC x lag
    plots/bar_pooled         - free + serial recall pooled
    plots/bar_by_instruction - free and serial recall side by side
    plots/bar_all_lags       - all lags -10..10, free + serial recall pooled
    plots/scatter            - event-level share of arrivals at lag +-1 vs PC (PC1-PC3)
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
PLOT_DIR = os.path.join(HERE, "plots")
REVISION = os.path.dirname(HERE)
ROOT = os.path.dirname(REVISION)
sys.path.append(ROOT)

from Constants import ALL_STORIES
from Semantics.topic_model.subject_event_recall import get_all_sub_events

FIG5D_PATH = os.path.join(REVISION, "Fig5D_Alt.csv")
PC_PATH = os.path.join(REVISION, "Fig5D_Alt_PrincipalComponentSpace.csv")

MIN_N = 10
N_TESTS = 6  # Bonferroni family for lag +-1: 3 PCs x 2 lags
N_DRAW = 10000
LAGS = [lag for lag in range(-10, 11) if lag != 0]
NEAR_LAGS = [-1, 1]  # lags shown in the bar and scatter plots
PCS = ["PC1", "PC2", "PC3"]
EXPS = {"Free recall": "anyorder", "Serial recall": "inorder"}
EXP_COLORS = {"Free recall": "#4c72b0", "Serial recall": "#dd8452"}
PC_COLORS = {"PC1": "#66c2a5", "PC2": "#fc8d62", "PC3": "#8da0cb"}
SEED = 0


def load_scores() -> dict[str, np.ndarray]:
    """PC scores per story, z-scored within story, shape (n_events, 3)."""
    fig5d = pd.read_csv(FIG5D_PATH)
    pcs = pd.read_csv(PC_PATH).iloc[:, :3].to_numpy()
    assert len(pcs) == len(fig5d), f"{PC_PATH} has {len(pcs)} rows but {FIG5D_PATH} has {len(fig5d)}"
    out = {}
    for story in ALL_STORIES:
        pc = pcs[(fig5d["narrative"] == story.replace("_", " ")).to_numpy()]
        out[story] = (pc - pc.mean(0)) / pc.std(0)
    return out


def transitions(story: str):
    """[(instruction, source events, destination events)] per participant, lag-0 dropped."""
    out = []
    for exp, version in EXPS.items():
        for seq in get_all_sub_events(story, version):
            seq = np.asarray(seq, int)
            keep = seq[:-1] != seq[1:]
            out.append((exp, seq[:-1][keep], seq[1:][keep]))
    return out


def slope_terms(z, a, b):
    """sum(xc*y), sum(xc^2) per (PC, lag), plus centered x and y; a leading draw axis is allowed."""
    x = z[b]
    xc = x - x.mean(-2, keepdims=True)
    y = ((b - a)[..., None] == np.array(LAGS)).astype(float)
    yc = y - y.mean(-2, keepdims=True)
    num = np.einsum("...tk,...tl->...kl", xc, y)
    den = (xc ** 2).sum(-2)[..., None] * np.ones(len(LAGS))
    return num, den, xc, yc


def analyze(scores):
    """Estimator B with cluster SEs and the random-pair null (range and p); also the event-level table."""
    rng = np.random.default_rng(SEED)
    obs, groups, centered, events = [], [], [], []
    # null slope terms summed over participants per condition (N_DRAW x PC x lag), kept as running sums for memory
    null_num = {g: 0 for g in ["Both", *EXPS]}
    null_den = {g: 0 for g in ["Both", *EXPS]}
    for story in ALL_STORIES:
        z = scores[story]
        n = len(z)
        trans = transitions(story)
        into = np.zeros(n)
        for _, _, b in trans:
            np.add.at(into, b, 1)
        kept = np.flatnonzero(into >= MIN_N)

        arrivals = {lag: np.zeros(n) for lag in LAGS}
        for exp, a, b in trans:
            m = np.isin(b, kept)
            a, b = a[m], b[m]
            for lag in LAGS:
                np.add.at(arrivals[lag], b[(b - a) == lag], 1)
            T = len(b)
            if T < 3 or (z[b].std(0) < 1e-9).any():
                continue
            num, den, xc, yc = slope_terms(z, a, b)
            rb = rng.choice(kept, (N_DRAW, T))
            ra = (rb + rng.integers(1, n, (N_DRAW, T))) % n  # uniform source != destination
            d_num, d_den, _, _ = slope_terms(z, ra, rb)
            for g in ("Both", exp):
                null_num[g] = null_num[g] + d_num
                null_den[g] = null_den[g] + d_den
            obs.append((num, den))
            groups.append(exp)
            centered.append((xc, yc))
        for e in kept:
            events.append(dict(story=story, event=e, n_in=into[e],
                               **{pc: z[e, k] for k, pc in enumerate(PCS)},
                               **{f"p{lag:+d}": arrivals[lag][e] / into[e] for lag in LAGS}))
    groups = np.array(groups)

    rows = []
    for g in ["Both", *EXPS]:
        idx = np.flatnonzero(np.ones(len(groups), bool) if g == "Both" else groups == g)
        num = sum(obs[i][0] for i in idx)
        den = sum(obs[i][1] for i in idx)
        slope = num / den
        null_slope = null_num[g] / null_den[g]  # N_DRAW x PC x lag
        meat = np.zeros_like(slope)
        for i in idx:
            xc, yc = centered[i]
            resid = yc[:, None, :] - slope[None] * xc[:, :, None]
            meat += (xc[:, :, None] * resid).sum(0) ** 2
        G = len(idx)
        se = np.sqrt(meat * G / (G - 1)) / den
        null_mean, null_sd = null_slope.mean(0), null_slope.std(0, ddof=1)
        z = (slope - null_mean) / np.sqrt(se ** 2 + null_sd ** 2)
        p = 2 * stats.norm.sf(np.abs(z))
        for k, pc in enumerate(PCS):
            for li, lag in enumerate(LAGS):
                nd = null_slope[:, k, li]
                rows.append(dict(
                    exp=g, pc=pc, lag=lag, slope=slope[k, li], se=se[k, li],
                    null_mean=null_mean[k, li], null_sd=null_sd[k, li], z=z[k, li], p=p[k, li],
                    null_lo=np.percentile(nd, 2.5), null_hi=np.percentile(nd, 97.5),
                    n_recalls=G,  # recalls with >= 3 transitions into kept events
                ))
    res = pd.DataFrame(rows)
    # Bonferroni over the PC x near-lag tests within each condition (the bar plots)
    near = res.lag.isin(NEAR_LAGS)
    res["p_bonf"] = np.where(near, np.minimum(res.p * N_TESTS, 1), np.nan)
    return res, pd.DataFrame(events)


def annotate(ax, x, q, fontsize):
    y = q.slope + np.sign(q.slope or 1) * (q.se + .004)
    ax.text(x, y, "p<0.001" if q.p_bonf < .001 else f"p={q.p_bonf:.2g}", ha="center", va="bottom" if q.slope >= 0 else "top",
            fontsize=fontsize, fontweight="bold" if q.p_bonf < .05 else "normal")


NULL_LABEL = "Null 95% (random event pairs)"


def null_box(ax, x, width, q, label=None):
    ax.add_patch(plt.Rectangle((x - width / 2, q.null_lo), width, q.null_hi - q.null_lo, facecolor="none",
                               edgecolor="#222", lw=1.1, ls="--", zorder=3, label=label))


def style(ax, pc):
    ax.axhline(0, color="k", lw=.8)
    ax.set_xticks([0, 1], ["Lag −1", "Lag +1"])
    ax.set_title(pc)
    ax.spines[["top", "right"]].set_visible(False)


YLABEL = "Slope: Δ P(lag) per SD of PC\n(pooled within-participant ± cluster SE)"
SUBTITLE = (f"events with ≥ {MIN_N} incoming transitions; within-participant slope;\n"
            f"p: slope vs null mean, z with cluster SE and null SD; Bonferroni ×{N_TESTS}; bold = P < .05")


def save(fig, name, dpi):
    os.makedirs(PLOT_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(PLOT_DIR, f"{name}.{ext}"), dpi=dpi)


def fit_ylim(fig, bottom, top):
    """Set the shared y-limits to at least (bottom, top), widened so every bar, error bar and null box fits."""
    ys = [v for ax in fig.axes for v in (ax.dataLim.y0, ax.dataLim.y1) if np.isfinite(v)]
    lo, hi = min(ys + [bottom]), max(ys + [top])
    pad = 0.12 * (hi - lo)
    fig.axes[0].set_ylim(min(bottom, lo - pad), max(top, hi + pad))


def plot_pooled(res):
    width = 0.6
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.4), sharey=True)
    for ax, pc in zip(axes, PCS):
        for j, lag in enumerate(NEAR_LAGS):
            q = res[(res.exp == "Both") & (res.pc == pc) & (res.lag == lag)].iloc[0]
            ax.bar(j, q.slope, width, color=PC_COLORS[pc], edgecolor="k", lw=.6)
            null_box(ax, j, width, q, NULL_LABEL if j == 0 else None)
            ax.errorbar(j, q.slope, yerr=q.se, color="k", capsize=3, lw=1, zorder=4)
            annotate(ax, j, q, 9)
        style(ax, pc)
        ax.set_xlim(-.6, 1.6)
    axes[0].set_ylabel(YLABEL)
    fit_ylim(fig, -0.085, 0.045)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle(f"Fig 7 with continuous PC of the destination event, free + serial recall pooled\n({SUBTITLE})", fontsize=11)
    fig.tight_layout()
    save(fig, "bar_pooled", 130)


def plot_by_instruction(res):
    width = 0.38
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    for ax, pc in zip(axes, PCS):
        for i, (exp, color) in enumerate(EXP_COLORS.items()):
            for j, lag in enumerate(NEAR_LAGS):
                q = res[(res.exp == exp) & (res.pc == pc) & (res.lag == lag)].iloc[0]
                x = j + (i - 0.5) * width
                ax.bar(x, q.slope, width, color=color, edgecolor="k", lw=.6, label=exp if j == 0 else None)
                null_box(ax, x, width, q, NULL_LABEL if (i, j) == (0, 0) else None)
                ax.errorbar(x, q.slope, yerr=q.se, color="k", capsize=3, lw=1, zorder=4)
                annotate(ax, x, q, 8)
        style(ax, pc)
    axes[0].set_ylabel(YLABEL)
    fit_ylim(fig, -0.09, 0.05)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle(f"Fig 7 with continuous PC of the destination event\n({SUBTITLE})", fontsize=11)
    fig.tight_layout()
    save(fig, "bar_by_instruction", 130)


def plot_all_lags(res):
    width = 0.7
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True, sharey=True)
    for ax, pc in zip(axes, PCS):
        q = res[(res.exp == "Both") & (res.pc == pc)].set_index("lag").loc[LAGS]
        ax.bar(LAGS, q.slope, width, color=PC_COLORS[pc], edgecolor="k", lw=.5)
        ax.errorbar(LAGS, q.slope, yerr=q.se, fmt="none", color="k", capsize=2, lw=.8, zorder=4)
        for lag, row in q.iterrows():
            null_box(ax, lag, width, row, NULL_LABEL if lag == LAGS[0] else None)
            if row.p < .05:
                ax.text(lag, row.slope + np.sign(row.slope) * (row.se + .003), "***" if row.p < .001 else "**" if row.p < .01 else "*",
                        ha="center", va="bottom" if row.slope >= 0 else "top", fontsize=10)
        ax.axhline(0, color="k", lw=.8)
        ax.axvspan(-1.5, 1.5, color="#f2f2f2", zorder=0)
        ax.set_title(pc, loc="left")
        ax.set_ylabel("Slope: Δ P(lag) per SD of PC\n(± cluster SE)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xticks(LAGS)
    axes[-1].set_xlabel("Lag (transition into destination event)")
    fit_ylim(fig, -0.085, 0.045)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle("Fig 7 with continuous PC of the destination event, all lags, free + serial recall pooled\n"
                 f"(events with ≥ {MIN_N} incoming transitions; pooled within-participant slope; "
                 "* P < .05, ** P < .01, *** P < .001, slope vs null mean with SE and null SD, uncorrected)", fontsize=11)
    fig.tight_layout()
    save(fig, "bar_all_lags", 120)


def plot_scatter(events):
    colors = dict(zip(ALL_STORIES, plt.cm.tab10.colors))
    fig, axes = plt.subplots(len(PCS), 2, figsize=(11, 4.2 * len(PCS)), sharex=True)
    for r, pc in enumerate(PCS):
        for c, lag in enumerate(NEAR_LAGS):
            ax = axes[r, c]
            x, y, w = events[pc], events[f"p{lag:+d}"], events.n_in
            for story in ALL_STORIES:
                m = events.story == story
                ax.scatter(x[m], y[m], s=w[m] / w.max() * 220 + 8, color=colors[story], alpha=.7,
                           edgecolor="k", lw=.4, label=story.replace("_", " ") if (r, c) == (0, 0) else None)
            # count-weighted slope within story (story fixed effects), drawn through the weighted means
            wm = lambda v: (v * w).groupby(events.story).transform("sum") / w.groupby(events.story).transform("sum")
            xc, yc = x - wm(x), y - wm(y)
            b1 = (w * xc * yc).sum() / (w * xc ** 2).sum()
            b0 = np.average(y, weights=w) - b1 * np.average(x, weights=w)
            xs = np.linspace(x.min(), x.max(), 10)
            ax.plot(xs, b0 + b1 * xs, "k-", lw=1.6)
            ax.text(.98, .97, f"weighted slope = {b1:+.3f}", transform=ax.transAxes, ha="right", va="top", fontsize=10)
            ax.set_title(f"{pc}, lag {lag:+d}")
            ax.set_ylabel(f"P(arrived via lag {lag:+d})")
            ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("PC score of destination event (z within story)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=5, fontsize=9, frameon=False)
    fig.suptitle("Share of transitions into each event that arrived at lag ±1, vs the event's PC\n"
                 f"(free + serial pooled; dot size = # transitions into event; events with < {MIN_N} dropped; "
                 "line = count-weighted fit within story)", fontsize=11)
    fig.tight_layout(rect=(0, .04, 1, 1))
    save(fig, "scatter", 120)


def main():
    res, events = analyze(load_scores())
    res.to_csv(os.path.join(HERE, "results.csv"), index=False)
    plot_pooled(res)
    plot_by_instruction(res)
    plot_all_lags(res)
    plot_scatter(events)
    print(f"{len(events)} events kept; recalls with >= 3 transitions: "
          f"{res[res.exp != 'Both'].groupby('exp').n_recalls.first().to_dict()}")
    print(res[res.lag.abs() == 1].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
