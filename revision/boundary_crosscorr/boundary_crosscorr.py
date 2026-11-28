"""Boundary-locked 11 x 11 cross-correlation of the prediction measures.

Reviewer question: why would surprisal precede button presses while Bayesian surprise and
entropy follow them, does the lagged relationship hold over the whole narrative, and are
some boundaries preceded by surprisal and others followed by entropy?

For every pair of measures (A, B) and every pair of word positions (i, j) in an 11-word
window around each event boundary (positions -5..+5, 0 = boundary word), the cell is the
Pearson correlation across boundaries of A at position i and B at position j. A positive
off-diagonal cell (A before, B after) means boundaries with high A before also tend to have
high B after; a cell near zero or negative means the two happen at different boundaries.

Measures are the TSI token measures in revision/token_measures (the same values behind the
BRPE and PCA figures), z-scored within each story. Boundaries are the 112 behavioral
consensus boundaries (event_boundary == 1).

Two references:
  * whole story: the same matrix with every word as an anchor, i.e. the ordinary lagged
    cross-correlation over the full narrative laid out in 2D;
  * random-onset null: anchors drawn at random from the same story with the same
    sentence-final status as each real boundary (as in the BRPE null), N_PERM times. The
    null absorbs the coupling built into the definitions (S_t and B_t share word t; B_t and
    H_{t+1} share the prediction after word t) and the smoothness of the TSI series.

Outputs (this folder):
  boundary_crosscorr_results.csv  - every cell: observed, whole-story, null mean/95%, p, p_fdr
  plots/boundary_crosscorr.[png|pdf]    - S x H, S x BS, H x BS: observed minus null mean, cells with FDR q < .05 outlined
  plots/whole_story_crosscorr.[png|pdf] - whole-story lagged cross-correlation curves
FDR is Benjamini-Hochberg across the 363 cells of the three cross-measure matrices; the transposed pairs are the
same cells and share their value, and same-measure cells are not part of the family (p_fdr is empty).
Run from the GPredicT root.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

sys.path.append(".")
from Constants import ALL_STORIES

HERE = os.path.dirname(os.path.abspath(__file__))
TOKEN_MEASURES_PATH = os.path.join(HERE, "..", "token_measures")
PLOT_DIR = os.path.join(HERE, "plots")
COLS = ["surprisal", "entropy", "bayesian_surprise"]
LABELS = ["Surprisal", "Entropy", "Bayesian surprise"]
OFF = np.arange(-5, 6)  # 11 positions, 0 = boundary word
MAX_LAG = 10
N_PERM = 10000
SEED = 0
PRE, POST = OFF < 0, OFF >= 0
PAIRS = [(0, 1), (0, 2), (1, 2)]  # S x H, S x BS, H x BS; the transposed pairs are the same cells


def load() -> list[dict]:
    """Per story: z-scored measures (words x 3), boundary words, sentence-final flags."""
    out = []
    for story in ALL_STORIES:
        d = pd.read_csv(os.path.join(TOKEN_MEASURES_PATH, f"{story}.csv"))
        X = d[COLS].to_numpy()
        X = (X - X.mean(0)) / X.std(0)
        sent = d.sentence_index.to_numpy()
        final = sent != np.r_[sent[1:], -1]
        valid = np.arange(-OFF[0], len(d) - OFF[-1])
        bounds = np.flatnonzero(d.event_boundary.to_numpy())
        assert np.isin(bounds, valid).all(), story
        out.append({"story": story, "X": X, "bounds": bounds, "final": final, "valid": valid})
    return out


def windows(stories: list[dict], anchors: list[np.ndarray]) -> np.ndarray:
    """Anchors x (3 measures * 11 positions), measure-major."""
    rows = [s["X"][a[:, None] + OFF].transpose(0, 2, 1).reshape(len(a), -1) for s, a in zip(stories, anchors)]
    return np.concatenate(rows)


def corr(W: np.ndarray) -> np.ndarray:
    """33 x 33 correlation of the window columns, reshaped to measure x measure x pos x pos."""
    C = np.corrcoef(W, rowvar=False)
    return C.reshape(3, len(OFF), 3, len(OFF)).transpose(0, 2, 1, 3)


def pre_post(W: np.ndarray) -> np.ndarray:
    """Correlation across anchors of each measure's pre-boundary mean with each measure's post-boundary mean (A pre x B post)."""
    W = W.reshape(len(W), 3, len(OFF))
    pre, post = W[:, :, PRE].mean(2), W[:, :, POST].mean(2)
    return np.corrcoef(pre, post, rowvar=False)[:3, 3:]


def null_draw(stories: list[dict], rng: np.random.Generator) -> list[np.ndarray]:
    """Random anchors per story, matching each real boundary's sentence-final status."""
    out = []
    for s in stories:
        pools = [s["valid"][s["final"][s["valid"]] == f] for f in (False, True)]
        f = s["final"][s["bounds"]]
        out.append(np.where(f, rng.choice(pools[1], len(f)), rng.choice(pools[0], len(f))))
    return out


def whole_story_xcorr(stories: list[dict]) -> np.ndarray:
    """Pooled lagged cross-correlation r_AB(k) = corr(A_t, B_{t+k}), measure x measure x lag."""
    lags = np.arange(-MAX_LAG, MAX_LAG + 1)
    out = np.zeros((3, 3, len(lags)))
    for li, k in enumerate(lags):
        a = np.concatenate([s["X"][max(0, -k):len(s["X"]) - max(0, k)] for s in stories])
        b = np.concatenate([s["X"][max(0, k):len(s["X"]) - max(0, -k)] for s in stories])
        out[:, :, li] = np.corrcoef(a, b, rowvar=False)[:3, 3:]
    return out


def fdr(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q values over the cells of PAIRS, mirrored to the transposed pairs; NaN for same-measure cells."""
    q = np.full(p.shape, np.nan)
    adjusted = multipletests(np.concatenate([p[a, b].ravel() for a, b in PAIRS]), method="fdr_bh")[1]
    for n, (a, b) in enumerate(PAIRS):
        q[a, b] = adjusted[n * len(OFF) ** 2:(n + 1) * len(OFF) ** 2].reshape(len(OFF), len(OFF))
        q[b, a] = q[a, b].T
    return q


def plot_boundary(obs, null_mean, q, path):
    diff = obs - null_mean
    lim = np.abs(diff).max()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    zero = np.flatnonzero(OFF == 0)[0]
    for ax, (a, b) in zip(axes, PAIRS):
        im = ax.imshow(diff[a, b], cmap="RdBu_r", vmin=-lim, vmax=lim, origin="lower")
        for i, j in zip(*np.nonzero(q[a, b] < 0.05)):
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="k", linewidth=1.2))
        ax.axhline(zero, color="0.4", linewidth=0.8, linestyle=":")
        ax.axvline(zero, color="0.4", linewidth=0.8, linestyle=":")
        ax.set_xticks(range(len(OFF)), OFF)
        ax.set_yticks(range(len(OFF)), OFF)
        ax.set_xlabel(f"{LABELS[b]} position")
        ax.set_ylabel(f"{LABELS[a]} position")
        ax.set_title(f"{LABELS[a]} x {LABELS[b]}")
    fig.colorbar(im, ax=axes, shrink=0.85, label="r (boundaries) minus null mean")
    fig.suptitle("Boundary-locked cross-correlation; outlined: FDR q < .05 vs random-onset null", y=1.0)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")


def plot_whole(xc, path):
    lags = np.arange(-MAX_LAG, MAX_LAG + 1)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for ax, (a, b) in zip(axes, [(0, 1), (0, 2), (2, 1)]):
        ax.axhline(0, color="0.8", linewidth=1)
        ax.axvline(0, color="0.8", linewidth=1)
        ax.plot(lags, xc[a, b], marker="o", markersize=3)
        ax.set_title(f"{LABELS[a]}(t) vs {LABELS[b]}(t+k)")
        ax.set_xlabel("lag k (words)")
    axes[0].set_ylabel("r, all words")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=300, facecolor="white")


def main():
    stories = load()
    rng = np.random.default_rng(SEED)
    W = windows(stories, [s["bounds"] for s in stories])
    obs, obs_pp = corr(W), pre_post(W)
    whole = corr(windows(stories, [s["valid"] for s in stories]))
    null = np.empty((N_PERM, 3, 3, len(OFF), len(OFF)))
    null_pp = np.empty((N_PERM, 3, 3))
    for n in range(N_PERM):
        Wn = windows(stories, null_draw(stories, rng))
        null[n], null_pp[n] = corr(Wn), pre_post(Wn)
    null_mean = null.mean(0)
    p = (np.abs(null - null_mean) >= np.abs(obs - null_mean)).mean(0)
    # Max-stat over all cells for family-wise control
    maxdev = np.abs(null - null_mean).reshape(N_PERM, -1).max(1)
    p_max = (maxdev[:, None, None, None, None] >= np.abs(obs - null_mean)).mean(0)
    q = fdr(p)

    rows = [{"measure_a": LABELS[a], "measure_b": LABELS[b], "pos_a": int(OFF[i]), "pos_b": int(OFF[j]),
             "observed": obs[a, b, i, j], "whole_story": whole[a, b, i, j], "null_mean": null_mean[a, b, i, j],
             "null_2.5": np.percentile(null[:, a, b, i, j], 2.5), "null_97.5": np.percentile(null[:, a, b, i, j], 97.5),
             "p": p[a, b, i, j], "p_fdr": q[a, b, i, j], "p_maxstat": p_max[a, b, i, j]}
            for a in range(3) for b in range(3) for i in range(len(OFF)) for j in range(len(OFF))]
    pd.DataFrame(rows).to_csv(os.path.join(HERE, "boundary_crosscorr_results.csv"), index=False)

    print(f"{len(W)} boundaries, window {OFF[0]}..{OFF[-1]}, {N_PERM} null draws")
    print("\nPre-boundary mean (rows, -5..-1) x post-boundary mean (cols, 0..+5), r across boundaries [null 95%], p")
    for a in range(3):
        for b in range(3):
            lo, hi = np.percentile(null_pp[:, a, b], [2.5, 97.5])
            pv = (np.abs(null_pp[:, a, b] - null_pp[:, a, b].mean()) >= abs(obs_pp[a, b] - null_pp[:, a, b].mean())).mean()
            print(f"  {LABELS[a]:>18} pre x {LABELS[b]:<18} post: r = {obs_pp[a, b]:+.3f} [{lo:+.3f}, {hi:+.3f}] p = {pv:.3f}")
    print(f"\nCells with p < .05: {(p < .05).sum()} of {p.size} (expected by chance ~{0.05 * p.size:.0f}); max-stat p < .05: {(p_max < .05).sum()}")
    cross = np.concatenate([q[a, b].ravel() for a, b in PAIRS])
    print(f"Cross-measure matrices: {(np.concatenate([p[a, b].ravel() for a, b in PAIRS]) < .05).sum()} of {cross.size} cells p < .05; FDR q < .05: {(cross < .05).sum()}; smallest q = {cross.min():.3f}")
    df = pd.DataFrame(rows)
    print(df[df.p < .05].sort_values("p").head(30).round(3).to_string(index=False))

    xc = whole_story_xcorr(stories)
    lags = np.arange(-MAX_LAG, MAX_LAG + 1)
    print("\nWhole-story lagged cross-correlation r(A_t, B_{t+k})")
    print(pd.DataFrame({f"{LABELS[a][:4]}->{LABELS[b][:4]}": xc[a, b] for a in range(3) for b in range(3) if a != b}, index=lags).round(3).to_string())

    os.makedirs(PLOT_DIR, exist_ok=True)
    plot_boundary(obs, null_mean, q, os.path.join(PLOT_DIR, "boundary_crosscorr"))
    plot_whole(xc, os.path.join(PLOT_DIR, "whole_story_crosscorr"))


if __name__ == "__main__":
    main()
