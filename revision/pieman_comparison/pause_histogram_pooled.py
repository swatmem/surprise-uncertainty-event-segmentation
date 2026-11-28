"""Pause durations (silences >= 0.3 s): our 5 stories pooled (male vs female voice) and Pieman.

Pauses come from ButtonPress/BP_Word_align/pauses.pause_intervals.

Output (plots/, as .png and .pdf): fig_pause_histogram_pooled
"""
import os

import matplotlib.pyplot as plt
import numpy as np

from ButtonPress.BP_Word_align.pauses import MIN_PAUSE, pause_intervals
from common import ALIGNER_PATH, ALL_STORIES, FIG_DIR, PIEMAN_ALIGNER, ROOT, VOICES

BINS = np.arange(0.3, 3.31, 0.1)


def durations(path):
    return np.array([b - a for a, b in pause_intervals(path, MIN_PAUSE)])


def main():
    groups = {v: np.concatenate([durations(os.path.join(ROOT, ALIGNER_PATH, f"{v}_{s}_output.txt")) for s in ALL_STORIES])
              for v in VOICES}
    groups["Pieman"] = durations(PIEMAN_ALIGNER)

    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8), sharex=True, sharey=True)
    for v, c in zip(VOICES, ("tab:blue", "tab:red")):
        d = groups[v]
        ax[0].hist(d, bins=BINS, weights=np.full(len(d), 100 / len(d)), color=c, alpha=0.5,
                   label=f"{v.lower()} AI voice (n={len(d)}, median {np.median(d):.2f} s)")
    d = groups["Pieman"]
    ax[1].hist(d, bins=BINS, weights=np.full(len(d), 100 / len(d)), color="k", alpha=0.7,
               label=f"live narrator (n={len(d)}, median {np.median(d):.2f} s)")
    ax[0].set_title("Our 5 stories (pooled)"); ax[1].set_title("Pieman")
    for a in ax:
        a.axvline(1.0, color="k", ls="--", lw=1)
        a.set_xlabel("Pause duration (s)"); a.legend(fontsize=9)
    ax[0].set_ylabel("% of pauses")
    fig.suptitle("Pause durations (silences >= 0.3 s); dashed line = 1 s")
    fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_pause_histogram_pooled.{ext}"), dpi=200)

    for name, d in groups.items():
        print(f"{name:7s} n={len(d):4d}  median {np.median(d):.2f}s  >=1s {np.mean(d >= 1) * 100:4.1f}%  max {d.max():.1f}s")


if __name__ == "__main__":
    main()
