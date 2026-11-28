"""Are human boundaries closer to HMM boundaries than chance?

For each human boundary word, the distance (in words) to the nearest HMM boundary sentence:
0 if the word lies inside an HMM boundary sentence, otherwise the number of words to the
nearest edge of one. The statistic is the mean distance over a story's human boundaries.

Null: circular shift. All of a story's human boundaries are rotated by one random offset,
which keeps their number and spacing but breaks their alignment with the HMM. The pooled
test rotates each story independently and averages over all human boundaries. p is
one-sided (null mean distance <= observed).

Output: distance_test_results.csv and plots/distance_test.png and .pdf. Run from the GPredicT root
(Constants.py reads relative paths).
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.append(".")
from Constants import ALL_STORIES, TOKEN_MEASURES_PATH
from hmm_human_boundaries import HUMAN_COLOR, INK, hmm_boundary_spans

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_CSV = os.path.join(HERE, "distance_test_results.csv")

N_PERM = 10000
SEED = 0
NULL_GRAY = "#b5b4b0"


def distance_to_hmm(n: int, spans: list[tuple[int, int]]) -> np.ndarray:
    """Distance in words from every word to the nearest HMM boundary sentence (0 inside one)."""
    w = np.arange(n)[:, None]
    a, b = np.array(spans).T
    return np.min(np.maximum(0, np.maximum(a - w, w - b)), 1)


def story_test(story: str, rng: np.random.Generator) -> tuple[dict, np.ndarray, np.ndarray]:
    df = pd.read_csv(os.path.join(TOKEN_MEASURES_PATH, f"{story}.csv"))
    n = len(df)
    dist = distance_to_hmm(n, hmm_boundary_spans(df))
    human = np.flatnonzero(df.event_boundary == 1)
    obs = dist[human]
    shifts = rng.integers(1, n, N_PERM)
    null = dist[(human[None, :] + shifts[:, None]) % n]  # permutations x boundaries
    row = summary_row(story, obs, null)
    return row, obs, null


def summary_row(story: str, obs: np.ndarray, null: np.ndarray) -> dict:
    null_mean = null.mean(1)
    return {
        "story": story,
        "n_human": len(obs),
        "mean_distance": obs.mean(),
        "median_distance": np.median(obs),
        "prop_inside": (obs == 0).mean(),
        "null_mean": null_mean.mean(),
        "null_lo": np.percentile(null_mean, 2.5),
        "null_hi": np.percentile(null_mean, 97.5),
        "null_prop_inside": (null == 0).mean(),
        "p_perm": (np.sum(null_mean <= obs.mean()) + 1) / (N_PERM + 1),
    }


def fmt_p(p: float) -> str:
    return f"p = {p:.4f}" if p >= 0.0001 else "p < 0.0001"


def plot(results: list[tuple[dict, np.ndarray]]):
    fig, axes = plt.subplots(1, len(results), figsize=(3.2 * len(results), 3.2))
    for ax, (row, null_mean) in zip(axes, results):
        ax.hist(null_mean, bins=40, color=NULL_GRAY, edgecolor="white", lw=0.3, label="Circular-shift null")
        ax.axvline(row["mean_distance"], color=HUMAN_COLOR, lw=2, label="Observed")
        ax.set_title(f"{row['story'].replace('_', ' ')}\n{fmt_p(row['p_perm'])}", color=INK, fontsize=10, loc="left")
        ax.set_xlabel("Mean distance (words)")
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9, loc="upper right", ncol=2)
    fig.suptitle("Human boundary distance to nearest HMM boundary", color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, "plots", f"distance_test.{ext}"), dpi=300)
    plt.close(fig)


def main():
    rng = np.random.default_rng(SEED)
    rows, obs_all, null_all, plotted = [], [], [], []
    for story in ALL_STORIES:
        row, obs, null = story_test(story, rng)
        rows.append(row)
        obs_all.append(obs)
        null_all.append(null)
        plotted.append((row, null.mean(1)))
    pooled = summary_row("Pooled", np.concatenate(obs_all), np.concatenate(null_all, 1))
    rows.append(pooled)
    plotted.append((pooled, np.concatenate(null_all, 1).mean(1)))

    res = pd.DataFrame(rows)
    res.to_csv(RESULTS_CSV, index=False)
    print(res.round(4).to_string(index=False))
    plot(plotted)


if __name__ == "__main__":
    main()
