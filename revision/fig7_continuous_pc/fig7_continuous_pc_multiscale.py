"""Continuous-PC lag regression (fig7_continuous_pc.py) repeated with the event boundaries at k = 10, 20, 30, 40.

fig7_continuous_pc.py uses the standard BPP events (bpp_events.pkl, the HMM-optimized K per story). Here each
k sheet of Fig5D_Alt_PC_multiscale.xlsx defines the story events instead:
  - story event vectors: reduce_arbitrary_model(story_model, boundary sentences), the same construction as
    bpp_events.pkl (checked: it reproduces bpp_events.pkl exactly from the Fig5D_Alt.csv boundaries);
  - recall transitions: each participant's recall events (recall_events.pkl, unchanged) are re-matched to the
    k story events by topic correlation (subject_event_recall.get_sub_events), lag 0 dropped;
  - predictor: the k sheet's PC1-PC3 scores (same PCA axes as the standard analysis), z-scored within story.
The estimator, cluster SEs, random-pair null, test and MIN_N exclusion are those of fig7_continuous_pc.analyze; this
script only swaps in the k-specific transitions and scores. The standard-event results are added as k = "std"
for comparison.

Inputs:
    revision/Fig5D_Alt_PC_multiscale.xlsx           - boundary sentences and PC scores per k
    revision/Fig5D_Alt.csv, ..._PrincipalComponentSpace.csv - standard events (k = "std")
    topic model pickles (story_model.pkl, recall_events.pkl)
Outputs (this folder):
    results_multiscale.csv         - slope, SE, null p, Bonferroni p (lag +-1), null range per k x instruction x PC x lag
    plots/bar_multiscale.[png|pdf] - lag -1 / +1 slopes by k, per PC and instruction
Run from the GPredicT root.
"""
import os
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REVISION = os.path.dirname(HERE)
sys.path.append(os.path.dirname(REVISION))
sys.path.append(HERE)

import fig7_continuous_pc as F
from Constants import ALL_STORIES, TOPIC_MODEL_PATH
from Semantics.topic_model.model_optimization import reduce_arbitrary_model
from Semantics.topic_model.subject_event_recall import _extract_sub_events_from_dict, get_sub_events

MULTISCALE_PATH = os.path.join(REVISION, "Fig5D_Alt_PC_multiscale.xlsx")
K_SHEETS = ["k=10", "k=20", "k=30", "k=40"]
PC_COLS = [f"Principal Component {i}" for i in (1, 2, 3)]
EXPS = ["Both", *F.EXPS]


def k_events(sheet: pd.DataFrame) -> tuple[dict, dict]:
    """Per story: PC scores z-scored within story, and the matched recall transitions."""
    scores, trans = {}, {}
    for story in ALL_STORIES:
        rows = sheet[sheet.narrative == story.replace("_", " ")].sort_values("sentence_index")
        sent = rows.sentence_index.to_numpy()
        assert sent[0] == 0, f"{story}: first event must start at sentence 0"
        pc = rows[PC_COLS].to_numpy()
        scores[story] = (pc - pc.mean(0)) / pc.std(0)

        story_model, _, _ = pickle.load(open(os.path.join(TOPIC_MODEL_PATH, story, "story_model.pkl"), "rb"))
        story_events = reduce_arbitrary_model(story_model, sent[1:])
        assert len(story_events) == len(sent)
        recall_events, _ = pickle.load(open(os.path.join(TOPIC_MODEL_PATH, story, "recall_events.pkl"), "rb"))
        out = []
        for exp, version in F.EXPS.items():
            for ev in _extract_sub_events_from_dict(recall_events, version):
                seq = get_sub_events(story_events, ev)
                keep = seq[:-1] != seq[1:]
                out.append((exp, seq[:-1][keep], seq[1:][keep]))
        trans[story] = out
    return scores, trans


def run_k(name: str, scores: dict, trans: dict | None) -> pd.DataFrame:
    original = F.transitions
    if trans is not None:
        F.transitions = lambda story: trans[story]  # analyze() looks transitions up in its module
    try:
        res, events = F.analyze(scores)
    finally:
        F.transitions = original
    res.insert(0, "k", name)
    res.insert(1, "n_events", sum(len(s) for s in scores.values()))
    res.insert(2, "n_events_kept", len(events))
    return res


def plot(res: pd.DataFrame) -> None:
    ks = list(dict.fromkeys(res.k))
    fig, axes = plt.subplots(len(EXPS), 3, figsize=(13, 9), sharey=True)
    width = 0.8 / len(ks)
    shades = plt.cm.Blues(np.linspace(0.35, 0.95, len(ks) - 1)).tolist() + ["#444"]
    for r, exp in enumerate(EXPS):
        for c, pc in enumerate(F.PCS):
            ax = axes[r, c]
            for i, k in enumerate(ks):
                for x, lag in enumerate(F.NEAR_LAGS):
                    q = res[(res.k == k) & (res.exp == exp) & (res.pc == pc) & (res.lag == lag)].iloc[0]
                    xi = x + (i - (len(ks) - 1) / 2) * width
                    ax.bar(xi, q.slope, width, yerr=q.se, color=shades[i], edgecolor="k", lw=.5, capsize=2,
                           label=f"k = {k}" if (x == 0 and r == 0 and c == 0) else None)
                    F.null_box(ax, xi, width, q)
                    if q.p_bonf < .05:
                        stars = "***" if q.p_bonf < .001 else "**" if q.p_bonf < .01 else "*"
                        ax.text(xi, q.slope + np.sign(q.slope) * (q.se + .003), stars, ha="center",
                                va="bottom" if q.slope >= 0 else "top", fontsize=8)
            F.style(ax, f"{pc} | {exp}")
        axes[r, 0].set_ylabel("Slope: Δ P(lag) per SD of PC")
    lo, hi = axes[0, 0].get_ylim()
    axes[0, 0].set_ylim(lo - .1 * (hi - lo), hi + .1 * (hi - lo))  # room for the asterisks
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=len(ks), frameon=False)
    fig.suptitle("Continuous-PC lag regression by number of BPP boundaries k (std = HMM-optimized K)\n"
                 f"p: slope vs null mean with cluster SE and null SD, Bonferroni ×{F.N_TESTS}: * p < .05, ** p < .01, *** p < .001; dashed box = 95% random-pair null; events with < {F.MIN_N} incoming transitions dropped",
                 fontsize=11)
    fig.tight_layout(rect=(0, .04, 1, 1))
    F.save(fig, "bar_multiscale", 150)


def main():
    sheets = pd.read_excel(MULTISCALE_PATH, sheet_name=K_SHEETS)
    parts = []
    for name in K_SHEETS:
        scores, trans = k_events(sheets[name])
        parts.append(run_k(name.split("=")[1], scores, trans))
        print(f"{name}: done")
    parts.append(run_k("std", F.load_scores(), None))
    res = pd.concat(parts, ignore_index=True)
    res.to_csv(os.path.join(HERE, "results_multiscale.csv"), index=False)
    plot(res)
    near = res[res.lag.abs() == 1].pivot_table(index=["exp", "pc", "lag"], columns="k", values="slope", sort=False)
    print(near.round(4).to_string())
    print(res.groupby("k", sort=False)[["n_events", "n_events_kept"]].first().to_string())


if __name__ == "__main__":
    main()
