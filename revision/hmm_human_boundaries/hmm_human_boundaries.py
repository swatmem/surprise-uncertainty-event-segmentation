"""Human and HMM event boundaries marked on the button-press proportion (BPP) signal.

Human boundaries are single words (event_boundary == 1 in the token measures tables, the
top K-1 BPP peaks). HMM boundaries are sentences, so each one is drawn as the word range
of the sentence that begins a new HMM event (where hmm_event_index changes; the first
event's onset at sentence 0 is not a boundary).

Output: plots/bpp_boundaries.png and .pdf, one panel per story. Run from the GPredicT root
(Constants.py reads relative paths).
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.append(".")
from Constants import ALL_STORIES, TOKEN_MEASURES_PATH

HERE = os.path.dirname(os.path.abspath(__file__))

BPP_COLOR = "#52514e"
HUMAN_COLOR = "#eb6834"
HMM_COLOR = "#2a78d6"
INK = "#0b0b0b"


def hmm_boundary_spans(df: pd.DataFrame) -> list[tuple[int, int]]:
    """(first word, last word) of each sentence that starts an HMM event, excluding the first event."""
    sent = df.groupby("sentence_index").hmm_event_index.first()
    onsets = sent.index[(sent != sent.shift()) & (sent.index > 0)]
    words = df.reset_index().groupby("sentence_index")["index"]
    first, last = words.min(), words.max()
    return [(first[s], last[s]) for s in onsets]


def plot_story(ax, story: str):
    df = pd.read_csv(os.path.join(TOKEN_MEASURES_PATH, f"{story}.csv"))
    spans = hmm_boundary_spans(df)
    human = df.index[df.event_boundary == 1]
    in_hmm = sum(any(a <= w <= b for a, b in spans) for w in human)

    for i, (a, b) in enumerate(spans):
        ax.axvspan(a - 0.5, b + 0.5, color=HMM_COLOR, alpha=0.25, lw=0, label="HMM boundary sentence" if i == 0 else None)
    ax.plot(df.index, df.button_press_prop, color=BPP_COLOR, lw=0.8, label="BPP")
    ax.vlines(human, 0, df.button_press_prop[human], color=HUMAN_COLOR, lw=1)
    ax.scatter(human, df.button_press_prop[human], color=HUMAN_COLOR, s=14, zorder=3, label="Human boundary word")

    ax.set_xlim(0, len(df) - 1)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("BPP")
    ax.set_title(
        f"{story.replace('_', ' ')}: {len(human)} human boundaries, {len(spans)} HMM boundaries, "
        f"{in_hmm} human boundaries inside an HMM boundary sentence",
        color=INK, fontsize=10, loc="left",
    )
    ax.spines[["top", "right"]].set_visible(False)
    print(f"{story}: human={len(human)} hmm={len(spans)} human_in_hmm={in_hmm}")


def main():
    fig, axes = plt.subplots(len(ALL_STORIES), 1, figsize=(16, 3 * len(ALL_STORIES)), sharey=True)
    for ax, story in zip(axes, ALL_STORIES):
        plot_story(ax, story)
    axes[-1].set_xlabel("Word index")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9, loc="upper right", ncol=3)
    fig.suptitle("Human and HMM event boundaries on button-press proportion", color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    os.makedirs(os.path.join(HERE, "plots"), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, "plots", f"bpp_boundaries.{ext}"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
