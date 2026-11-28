"""Serial position (primacy / recency) and lag-CRP of Exp 3 free recall, at the event level.

Each recall event is matched to the BPP story event with the highest topic correlation
(get_sub_events); a story event is recalled if any recall event matches it. Participants
whose recall HMM fit failed are left out. All participants from all stories are pooled.

Serial position: per participant, proportion recalled of the first 3, middle 3 and last 3
events; one-way repeated-measures ANOVA on bin, then primacy vs middle and recency vs middle
paired t-tests.

Lag-CRP: transitions between successive first recalls in the matched-event output sequence
(repeats and the transitions into and out of them are excluded); CRP(lag) = actual /
possible per participant (Kahana, 1996). Lag +1 vs -1 is a paired t-test over participants
with both lags defined.

Output: plots/serial_position_crp.png; stats are printed. Run from the GPredicT root.
"""
import os
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist
from statsmodels.stats.anova import AnovaRM

sys.path.append(".")
sys.path.append(os.path.join("revision", "recall_event_pairs"))
from Constants import ALL_STORIES, ONLINE_EXP_VERSIONS, TOPIC_MODEL_PATH
from Semantics.recall_data_utils import load_recall_data_by_story
from build_recall_event_pairs import align_events_to_models

PLOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots", "serial_position_crp.png")
BIN = 3
BINS = ["Primacy", "Middle", "Recency"]
INK = "#222222"


def load_sequences(story: str) -> tuple[int, list[dict]]:
    """Matched narrative-event sequence (0-based, output order) for each participant with events."""
    bpp_events, _ = pickle.load(open(os.path.join(TOPIC_MODEL_PATH, story, "bpp_events.pkl"), "rb"))
    models = pickle.load(open(os.path.join(TOPIC_MODEL_PATH, story, "recall_models.pkl"), "rb"))
    events, times = pickle.load(open(os.path.join(TOPIC_MODEL_PATH, story, "recall_events.pkl"), "rb"))
    out = []
    for version in ONLINE_EXP_VERSIONS:
        recalls = load_recall_data_by_story(story, load_version=version).reset_index(drop=True)
        assert len(recalls) == len(models[version])
        which = align_events_to_models(models[version], events[version], times[version])
        for j, p in enumerate(which):
            seq = np.argmax(1 - cdist(bpp_events, events[version][j], "correlation"), axis=0)
            out.append({"subject": f"{story}|{recalls.loc[p, 'participant']}|{version}", "seq": seq})
    return bpp_events.shape[0], out


def lag_crp(seq: np.ndarray, n: int) -> np.ndarray:
    """CRP for lags -(n-1)..(n-1); NaN where no transition was possible."""
    actual, possible = np.zeros(2 * n - 1), np.zeros(2 * n - 1)
    seen, first = set(), []
    for item in seq:
        first.append(item not in seen)
        seen.add(item)
    recalled = set()
    for i in range(len(seq) - 1):
        recalled.add(seq[i])
        if first[i] and first[i + 1]:
            avail = np.array([k for k in range(n) if k not in recalled])
            possible[avail - seq[i] + n - 1] += 1
            actual[seq[i + 1] - seq[i] + n - 1] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(possible > 0, actual / possible, np.nan)


def fmt_p(p: float) -> str:
    return f"p = {p:.3f}" if p >= 0.001 else f"p = {p:.0e}".replace("e-0", "e-")


def paired(a: pd.Series, b: pd.Series, label: str) -> float:
    t, p = stats.ttest_rel(a, b)
    print(f"{label}: t({len(a) - 1}) = {t:.2f}, {fmt_p(p)} ({a.mean():.3f} vs {b.mean():.3f})")
    return p


def stars(p: float) -> str:
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def bracket(ax, x1: float, x2: float, y: float, h: float, p: float) -> None:
    ax.plot([x1 + 0.1, x2 - 0.1], [y, y], color=INK, lw=0.6)
    ax.text((x1 + x2) / 2, y - h, stars(p), ha="center", va="bottom", color=INK, fontsize=7)


def plot(sp: pd.DataFrame, crp: pd.DataFrame, anova: str, p_prim: float, p_rec: float, p_lag: float) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.8), gridspec_kw={"width_ratios": [3, 2]})
    ax = axes[0]
    m, se = sp[BINS].mean(), sp[BINS].sem()
    ax.bar(range(3), m, yerr=se, color=["#4C72B0", "#BBBBBB", "#DD8452"], capsize=4, width=0.6)
    ax.set_xticks(range(3), BINS)
    top = (m + se).max()
    bracket(ax, 0, 1, top + 0.03, 0.005, p_prim)
    bracket(ax, 1, 2, top + 0.03, 0.005, p_rec)
    ax.set_ylim(0, top + 0.12)
    ax.set_ylabel("P(recall)")
    ax.set_title(f"Serial position (n = {len(sp)})", color=INK, fontsize=11, loc="left")
    ax.text(0.02, 0.98, anova, transform=ax.transAxes, va="top", fontsize=8, color=INK)
    ax = axes[1]
    m, se = crp[[-1, 1]].mean(), crp[[-1, 1]].sem()
    ax.bar(range(2), m, yerr=se, color=["#4C72B0", "#DD8452"], capsize=4, width=0.6)
    ax.set_xticks(range(2), ["Lag -1", "Lag +1"])
    top = (m + se).max()
    bracket(ax, 0, 1, top + 0.015, 0.003, p_lag)
    ax.set_ylim(0, top + 0.05)
    ax.set_ylabel("Conditional response probability")
    ax.set_title(f"Lag-CRP (n = {len(crp)})", color=INK, fontsize=11, loc="left")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(PLOT), exist_ok=True)
    fig.savefig(PLOT, dpi=300)
    fig.savefig(PLOT.replace(".png", ".pdf"))
    plt.close(fig)


if __name__ == "__main__":
    sp_rows, crp_rows = [], []
    for story in ALL_STORIES:
        n, subs = load_sequences(story)
        mid = (n - BIN) // 2
        bins = {"Primacy": slice(0, BIN), "Middle": slice(mid, mid + BIN), "Recency": slice(n - BIN, n)}
        for s in subs:
            rec = np.zeros(n)
            rec[s["seq"]] = 1
            sp_rows.append({"subject": s["subject"], **{b: rec[i].mean() for b, i in bins.items()}})
            c = lag_crp(s["seq"], n)
            crp_rows.append({-1: c[n - 2], 1: c[n]})
    sp, crp = pd.DataFrame(sp_rows), pd.DataFrame(crp_rows).dropna()

    long = sp.melt(id_vars="subject", value_vars=BINS, var_name="bin", value_name="recall")
    a = AnovaRM(long, "recall", "subject", within=["bin"]).fit().anova_table.iloc[0]
    anova = f"RM-ANOVA: F({a['Num DF']:.0f}, {a['Den DF']:.0f}) = {a['F Value']:.2f}, {fmt_p(a['Pr > F'])}"
    print(anova)
    p_prim = paired(sp["Primacy"], sp["Middle"], "Primacy vs Middle")
    p_rec = paired(sp["Recency"], sp["Middle"], "Recency vs Middle")
    p_lag = paired(crp[1], crp[-1], "Lag +1 vs -1")
    plot(sp, crp, anova, p_prim, p_rec, p_lag)
