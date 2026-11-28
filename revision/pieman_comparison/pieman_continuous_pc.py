"""Continuous-PC lag regression (revision/fig7_continuous_pc) on Pieman, next to GPredicT (free + serial pooled).

Pieman inputs come from the PieMan pipeline (PieMan/derived):
  - recall transitions: Raccah et al. (2024) spoken recalls (116 participants; asked to recall in order where possible but told
    detail matters more than order, so between GPredicT's free and serial conditions), matched to the
    25 BPP events in bpp_events.pkl, lag 0 dropped, as fig7_continuous_pc.transitions does for GPredicT;
  - predictor: the boundary-sentence measures in Fig5D_Alt_PieMan.csv projected onto GPredicT's PC axes
    (build_fig5d.PCSpace fit on revision/Fig5D_Alt.csv), then z-scored within the story.
The estimator, cluster SEs, random-pair null, test, MIN_N exclusion and Bonferroni correction are those of
fig7_continuous_pc.analyze. GPredicT bars are the pooled ("Both") rows of fig7_continuous_pc/results.csv, as in its main figure.
The Raccah recall events are stored under the "inorder" key (PieMan pipeline s10).

Output: plots/pieman_continuous_pc.png and .pdf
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
sys.path += [os.path.dirname(REVISION), REVISION, os.path.join(REVISION, "fig7_continuous_pc")]

import build_fig5d
import fig7_continuous_pc as F
from common import FIG_DIR, PIEMAN_DERIVED
from Semantics.topic_model.subject_event_recall import _extract_sub_events_from_dict, get_sub_events

TOPIC_DIR = os.path.join(PIEMAN_DERIVED, "Semantics/topic_model/results/PieMan")
PIEMAN_FIG5D = os.path.join(PIEMAN_DERIVED, "Fig5D_Alt_PieMan.csv")
GPREDICT_RESULTS = os.path.join(REVISION, "fig7_continuous_pc", "results.csv")
EXP = "Serial recall"  # condition key the Raccah recalls are stored under
GPREDICT_EXP = "Both"  # GPredicT free + serial pooled
COLORS = {"GPredicT": "#8c8c8c", "Pieman": "#55a868"}


def pieman_inputs() -> tuple[np.ndarray, list]:
    """Pieman PC scores (z within story) and recall transitions."""
    story_events, _ = pickle.load(open(os.path.join(TOPIC_DIR, "bpp_events.pkl"), "rb"))
    recall_events, _ = pickle.load(open(os.path.join(TOPIC_DIR, "recall_events.pkl"), "rb"))
    trans = []
    for ev in _extract_sub_events_from_dict(recall_events, F.EXPS[EXP]):
        seq = np.asarray(get_sub_events(story_events, ev), int)
        keep = seq[:-1] != seq[1:]
        trans.append((EXP, seq[:-1][keep], seq[1:][keep]))

    rows = pd.read_csv(PIEMAN_FIG5D)
    assert len(rows) == len(story_events), f"{len(rows)} Fig5D rows but {len(story_events)} BPP events"
    pc = build_fig5d.PCSpace(pd.read_csv(build_fig5d.OUT_PATH)).project(rows).to_numpy()
    return (pc - pc.mean(0)) / pc.std(0), trans


def analyze_pieman() -> tuple[pd.DataFrame, int]:
    z, trans = pieman_inputs()
    saved = F.ALL_STORIES, F.EXPS, F.transitions
    F.ALL_STORIES, F.EXPS, F.transitions = ["PieMan"], {EXP: F.EXPS[EXP]}, lambda story: trans
    try:
        res, events = F.analyze({"PieMan": z})
    finally:
        F.ALL_STORIES, F.EXPS, F.transitions = saved
    return res[res.exp == EXP], len(events)


def plot(results: dict[str, pd.DataFrame], n_kept: int) -> None:
    width = 0.38
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    for ax, pc in zip(axes, F.PCS):
        for i, (name, res) in enumerate(results.items()):
            for j, lag in enumerate(F.NEAR_LAGS):
                q = res[(res.pc == pc) & (res.lag == lag)].iloc[0]
                x = j + (i - 0.5) * width
                ax.bar(x, q.slope, width, color=COLORS[name], edgecolor="k", lw=.6,
                       label=f"{name} (n = {q.n_recalls} recalls)" if j == 0 else None)
                F.null_box(ax, x, width, q, F.NULL_LABEL if (i, j) == (0, 0) else None)
                ax.errorbar(x, q.slope, yerr=q.se, color="k", capsize=3, lw=1, zorder=4)
                F.annotate(ax, x, q, 8)
        F.style(ax, pc)
    axes[0].set_ylabel(F.YLABEL)
    F.fit_ylim(fig, -0.09, 0.05)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle("Continuous PC of the destination event: GPredicT (free + serial pooled) vs Pieman\n"
                 f"(both datasets: events with ≥ {F.MIN_N} incoming transitions, Pieman {n_kept} of 25; "
                 "n = recalls with ≥ 3 transitions into those events;\n"
                 f"within-participant slope; p: slope vs null mean, z with cluster SE and null SD; Bonferroni ×{F.N_TESTS}; bold = P < .05)",
                 fontsize=11)
    fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"pieman_continuous_pc.{ext}"), dpi=130)


def main():
    gp = pd.read_csv(GPREDICT_RESULTS)
    pieman, n_kept = analyze_pieman()
    results = {"GPredicT": gp[gp.exp == GPREDICT_EXP], "Pieman": pieman}
    plot(results, n_kept)
    cols = ["pc", "lag", "slope", "se", "p_bonf", "null_lo", "null_hi"]
    for name, res in results.items():
        print(f"\n{name}")
        print(res[res.lag.isin(F.NEAR_LAGS)][cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
