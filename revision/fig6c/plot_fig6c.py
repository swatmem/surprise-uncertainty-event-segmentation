"""Fig 6C: event recall as a function of each principal component, with the corrected prediction measures.

Inputs (written by revision/build_fig5d.py):
    revision/Fig5D_Alt.csv                         - narrative and logit event recall (recall_perf_all) per event
    revision/Fig5D_Alt_PrincipalComponentSpace.csv - PC1-PC3 scores, same row order
    revision/Fig5D_Alt_PC_loadings.csv             - loadings; each panel title shows the loading scores of Fig 6B
                                                     (loading x sqrt(eigenvalue), the measure-component correlation)

For each PC, a linear mixed effects model (narrative as grouping factor) predicts logit event recall from the PC
score, as in the manuscript. Events whose recall is 0 or 1 (infinite logit) are left out. Markers are events,
coloured by narrative; darker colours are longer narratives (word count).

Output: plots/fig6c.png and .pdf. Run from the GPredicT root.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

HERE = os.path.dirname(os.path.abspath(__file__))
REVISION = os.path.dirname(HERE)
sys.path.append(os.path.dirname(REVISION))

from Constants import STORY_WORD_COUNTS

SHADES = ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]  # light to dark = short to long narrative
MEASURE_ABBR = {"Surprisal": "Sur", "Entropy": "Ent", "Bayesian Surprise": "BS"}


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    events = pd.read_csv(os.path.join(REVISION, "Fig5D_Alt.csv"))
    scores = pd.read_csv(os.path.join(REVISION, "Fig5D_Alt_PrincipalComponentSpace.csv"))
    assert len(scores) == len(events)
    events[["PC1", "PC2", "PC3"]] = scores.to_numpy()
    table = pd.read_csv(os.path.join(REVISION, "Fig5D_Alt_PC_loadings.csv"), index_col=0)
    explained = table.loc["Variance explained"]
    loadings = table.drop(index="Variance explained")
    loadings = loadings * np.sqrt(explained * len(loadings))  # loading scores, as in Fig 6B
    return events[np.isfinite(events.recall_perf_all)].reset_index(drop=True), loadings


def main():
    events, loadings = load()
    lengths = {story.replace("_", " "): n for story, n in STORY_WORD_COUNTS.items()}
    order = sorted(events.narrative.unique(), key=lambda n: lengths[n])
    color = dict(zip(order, SHADES))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    for k, ax in enumerate(axes):
        pc = f"PC{k + 1}"
        fit = smf.mixedlm(f"recall_perf_all ~ {pc}", events, groups=events["narrative"]).fit(reml=True, method=["lbfgs", "powell"])
        beta, p = fit.params[pc], fit.pvalues[pc]
        for narrative in order:
            d = events[events.narrative == narrative]
            ax.scatter(d[pc], d.recall_perf_all, s=30, color=color[narrative], edgecolor="k", linewidth=0.6, zorder=3,
                       label=f"{narrative} ({lengths[narrative]} words)")
        xs = np.linspace(events[pc].min(), events[pc].max(), 20)
        ax.plot(xs, fit.params["Intercept"] + beta * xs, "k--", linewidth=1.2, zorder=2)
        ax.text(0.97, 0.04, f"β = {beta:.3f}, P = {p:.2g}", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=10, fontweight="bold" if p < 0.05 else "normal")
        composition = ", ".join(f"{MEASURE_ABBR[m]} {loadings.loc[m, f'Principal Component {k + 1}']:+.2f}" for m in loadings.index)
        ax.set_title(f"Principal Component {k + 1}\n({composition})", fontsize=11)
        ax.set_xlabel("Principal Component Projection")
        ax.spines[["top", "right"]].set_visible(False)
        print(f"{pc}: beta = {beta:+.3f}, SE = {fit.bse[pc]:.3f}, z = {fit.tvalues[pc]:+.2f}, P = {p:.3g}")
    axes[0].set_ylabel("Probability of event recall (logit)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(order), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    os.makedirs(os.path.join(HERE, "plots"), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, "plots", f"fig6c.{ext}"), dpi=300)
    print(f"{len(events)} events")


if __name__ == "__main__":
    main()
