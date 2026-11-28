"""Plot each prediction measure's loading on each principal component of Fig 5D, in the style of Fig 6B.

Input: revision/Fig5D_Alt_PC_loadings.csv (written by revision/build_fig5d.py), which holds unit-length loadings
and the variance explained. As in Fig 6B, the plotted "PC loading score" is the loading scaled by the square
root of the component's eigenvalue, i.e. the correlation between the measure and the component score. The
measures are z-scored, so the eigenvalue is the variance explained times the number of measures.

Output: plots/pc_loadings.png and .pdf. Run from the GPredicT root.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LOADINGS_PATH = os.path.join(os.path.dirname(HERE), "Fig5D_Alt_PC_loadings.csv")
PC_COLORS = ["#66c2a5", "#fc8d62", "#8da0cb"]  # the PC colours of Fig 6 and Fig 7
LABELS = {"Bayesian Surprise": "Bayesian\nSurprise"}


def main():
    table = pd.read_csv(LOADINGS_PATH, index_col=0)
    explained = table.loc["Variance explained"]
    loadings = table.drop(index="Variance explained")
    scores = loadings * np.sqrt(explained * len(loadings))  # measure-component correlations

    fig, axes = plt.subplots(1, len(scores.columns), figsize=(12, 3.6), sharey=True)
    for k, (ax, component) in enumerate(zip(axes, scores.columns)):
        ax.bar(range(len(scores)), scores[component], width=0.6, color=PC_COLORS[k], edgecolor="k", linewidth=1)
        ax.axhline(0, color="k", linewidth=1)
        ax.set_title(f"{component}\n({explained[component]:.0%} of variance)", fontsize=11, fontweight="bold")
        ax.set_xticks(range(len(scores)), [LABELS.get(m, m) for m in scores.index], fontsize=9)
        ax.tick_params(axis="x", length=0)
        ax.set_ylabel("PC loading score")
        ax.yaxis.set_tick_params(labelleft=True)
        for side in ("top", "right", "bottom"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylim(-1, 1)
    axes[0].set_yticks([-1, -0.5, 0, 0.5, 1])
    fig.tight_layout()
    os.makedirs(os.path.join(HERE, "plots"), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, "plots", f"pc_loadings.{ext}"), dpi=300)
    print(scores.round(2).to_string())


if __name__ == "__main__":
    main()
