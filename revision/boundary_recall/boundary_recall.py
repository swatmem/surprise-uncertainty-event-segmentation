"""Free recall (Exp 3) of story sentences near event boundaries (Exp 1/2).

Reviewer point 5: is memory better for information around event boundaries? Each story
sentence gets a topic vector from the story LDA (the same model as story_model.pkl,
refit and checked to match). Each of a participant's recall windows (recall_models.pkl,
5-sentence windows) is matched to its best-correlated story sentence, as in
get_sub_events, and a sentence counts as recalled if any window matches it. Sentences
with perfectly correlated topic vectors (most load on a single topic, and correlation
ignores shift and scale) tie, so each window's match is split evenly across its tied
sentences and a sentence's score is its probability of being recalled under random
tie-breaking (crediting every tied sentence inflates whole groups of near-duplicate
sentences together and roughly doubles the shift null's spread). Recall is residualized within participant on serial
position (linear + quadratic) and log content-word count, and the participant's mean is
added back, so scores stay in recall-probability units.
Boundaries are the online BPP boundary sentences saved in bpp_events.pkl (the same ones
used for the Exp 3 topic-model events).

Sentences are split into the boundary itself, the 2 sentences before it, and the 2
after it (before/after exclude sentences that are themselves boundaries); each is
contrasted with all remaining sentences, and before minus after is tested directly.

Significance uses a story-level circular-shift null: all of a story's boundaries are
rotated by one random offset shared by every participant, since participants share the
same sentences and per-participant t-tests are inflated. Profile error bars are participant
SEM, so they show agreement across participants given these sentences; the null band is
the inference.

Output (plots/, as .png and .pdf): boundary_recall (pooled offset profile),
boundary_recall_by_story, boundary_recall_results.csv,
boundary_recall_profile.csv. If the CSVs exist the analysis is not rerun, so delete them
to recompute. Run from the GPredicT root (Constants.py reads relative paths).
"""
import json
import os
import pickle
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

sys.path.append(".")
from Constants import ALL_STORIES, ONLINE_EXP_VERSIONS, SEMANTIC_PARAMS, STORY_WINDOW, TOPIC_MODEL_PATH

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_CSV = os.path.join(HERE, "boundary_recall_results.csv")
PROFILE_CSV = os.path.join(HERE, "boundary_recall_profile.csv")

N_PERM = 2000
OFFSETS = np.arange(-4, 5)
NEAR = 2  # sentences before / after a boundary
REGIONS = ["boundary", "before", "after"]
SEED = 0

BLUE = "#2a78d6"
REGION_COLORS = {"boundary": "#2a78d6", "before": "#eb6834", "after": "#1baf7a"}
NULL_GRAY = "#d9d8d4"
INK = "#0b0b0b"
INK_2 = "#52514e"


def residualize(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    X = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta


def boundary_mask(idx: np.ndarray, n: int) -> np.ndarray:
    m = np.zeros(n, bool)
    m[idx % n] = True
    return m


def region_masks(bs: np.ndarray, n: int) -> dict[str, np.ndarray]:
    """Boundary sentences, the NEAR sentences before and after them (minus boundaries), and the rest."""
    bound = boundary_mask(bs, n)
    before, after = np.zeros(n, bool), np.zeros(n, bool)
    for k in range(1, NEAR + 1):
        before[bs[bs - k >= 0] - k] = True
        after[bs[bs + k < n] + k] = True
    before &= ~bound
    after &= ~bound
    return {"boundary": bound, "before": before, "after": after, "rest": ~(bound | before | after)}


def region_contrasts(Zr: np.ndarray, bs: np.ndarray) -> dict[str, np.ndarray]:
    """Per-participant mean recall probability in each region minus the rest, plus before minus after."""
    m = region_masks(bs, Zr.shape[1])
    rest = np.nanmean(Zr[:, m["rest"]], 1)
    out = {r: np.nanmean(Zr[:, m[r]], 1) - rest for r in REGIONS}
    out["before_minus_after"] = out["before"] - out["after"]
    return out


def profile(Zr: np.ndarray, bs: np.ndarray) -> np.ndarray:
    """Per-participant mean recall probability at each offset from the boundaries (participants x offsets)."""
    n = Zr.shape[1]
    out = np.full((len(Zr), len(OFFSETS)), np.nan)
    for j, k in enumerate(OFFSETS):
        idx = bs + k
        idx = idx[(idx >= 0) & (idx < n)]
        out[:, j] = np.nanmean(Zr[:, idx], 1)
    return out


def boundary_sentences(story: str) -> np.ndarray:
    """BPP boundary sentence indices from bpp_events.pkl."""
    return pickle.load(open(os.path.join(TOPIC_MODEL_PATH, story, "bpp_events.pkl"), "rb"))[1]


def story_recall_scores(story: str) -> np.ndarray:
    """Covariate-adjusted recall probability (participants x story sentences)."""
    path = os.path.join(TOPIC_MODEL_PATH, story)
    story_model, text_windows, _ = pickle.load(open(os.path.join(path, "story_model.pkl"), "rb"))
    recall_models = pickle.load(open(os.path.join(path, "recall_models.pkl"), "rb"))
    n = story_model.shape[0] - (STORY_WINDOW - 1)
    sentences = json.load(open(os.path.join(path, "bound_sentences.json")))[:n]

    vectorizer = CountVectorizer(stop_words="english")
    X = vectorizer.fit_transform(text_windows)
    lda = LatentDirichletAllocation(**SEMANTIC_PARAMS["params"]).fit(X)
    assert np.allclose(lda.transform(X), story_model), f"LDA refit does not match story_model for {story}"

    Xs = vectorizer.transform(sentences)
    n_words = np.asarray(Xs.sum(1)).ravel()
    sent_vecs = lda.transform(Xs)

    recalls = [r for v in ONLINE_EXP_VERSIONS for r in recall_models[v]]
    S = np.stack([recall_probability(sent_vecs, R) for R in recalls])
    pos = np.arange(n) / (n - 1)
    covars = np.column_stack([pos, pos**2, np.log1p(n_words)])
    return np.stack([residualize(row, covars) + row.mean() for row in S])


def recall_probability(sent_vecs: np.ndarray, R: np.ndarray) -> np.ndarray:
    """P(sentence is some recall window's best match), with ties broken uniformly at random."""
    M = 1 - cdist(sent_vecs, R, "correlation")
    T = np.isclose(M, np.nanmax(M, 0))
    return 1 - np.prod(1 - T / T.sum(0), 1)


def run() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(SEED)
    keys = REGIONS + ["before_minus_after"]
    rows, prof_obs, prof_rows = [], [], []
    pooled = {k: [] for k in keys}
    pooled_null = {k: np.zeros(N_PERM) for k in keys}
    pooled_prof_null = np.zeros((N_PERM, len(OFFSETS)))
    n_total = 0
    for story in ALL_STORIES:
        Zr = story_recall_scores(story)
        n = Zr.shape[1]
        bs = boundary_sentences(story)
        obs = region_contrasts(Zr, bs)
        shifts = rng.integers(3, n - 3, N_PERM)
        null = {k: np.zeros(N_PERM) for k in keys}
        story_prof_null = np.zeros((N_PERM, len(OFFSETS)))
        for i, s in enumerate(shifts):
            sb = (bs + s) % n
            for k, v in region_contrasts(Zr, sb).items():
                null[k][i] = v.mean()
            story_prof_null[i] = np.nanmean(profile(Zr, sb), 0)
        pooled_prof_null += story_prof_null * len(Zr)
        for k in keys:
            rows.append(summary_row(story, k, obs[k], null[k], n_boundaries=len(bs)))
            pooled[k].append(obs[k])
            pooled_null[k] += null[k] * len(Zr)
        P = profile(Zr, bs)
        prof_obs.append(P)
        prof_rows.append(profile_frame(story, P, story_prof_null))
        n_total += len(Zr)

    for k in keys:
        rows.append(summary_row("Pooled", k, np.concatenate(pooled[k]), pooled_null[k] / n_total))

    prof_rows.append(profile_frame("Pooled", np.concatenate(prof_obs), pooled_prof_null / n_total))
    return pd.DataFrame(rows), pd.concat(prof_rows, ignore_index=True)


def profile_frame(story: str, P: np.ndarray, null_prof: np.ndarray) -> pd.DataFrame:
    """Observed offset profile (mean, participant SEM) with its 95% shifted-boundary null band."""
    return pd.DataFrame({
        "story": story,
        "offset": OFFSETS,
        "mean": np.nanmean(P, 0),
        "sem": stats.sem(P, 0, nan_policy="omit"),
        "null_lo": np.percentile(null_prof, 2.5, 0),
        "null_hi": np.percentile(null_prof, 97.5, 0),
    })


def summary_row(story: str, contrast_name: str, d: np.ndarray, null: np.ndarray, n_boundaries: int | None = None) -> dict:
    """One-sided shift-null p for region contrasts, two-sided (centered on the null mean) for before minus after."""
    if contrast_name == "before_minus_after":
        p = (np.sum(np.abs(null - null.mean()) >= abs(d.mean() - null.mean())) + 1) / (N_PERM + 1)
    else:
        p = (np.sum(null >= d.mean()) + 1) / (N_PERM + 1)
    return {
        "story": story,
        "contrast": contrast_name,
        "n_participants": len(d),
        "n_boundaries": n_boundaries,
        "diff": d.mean(),
        "sem": stats.sem(d, nan_policy="omit"),
        "null_lo": np.percentile(null, 2.5),
        "null_hi": np.percentile(null, 97.5),
        "p_shift": p,
    }


def plot_profile(ax, prof: pd.DataFrame, title: str, legend: bool = True):
    ax.fill_between(prof["offset"], prof["null_lo"], prof["null_hi"], color=NULL_GRAY, lw=0, label="Shifted-boundary null (95%)")
    ax.axvline(0, color=INK_2, lw=0.8, ls=":")
    ax.errorbar(prof["offset"], prof["mean"], yerr=prof["sem"], color=BLUE, lw=2, marker="o", ms=5, capsize=0, label="Observed (±SEM)")
    ax.set_xticks(OFFSETS)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK_2)
    if legend:
        hi = max(prof["null_hi"].max(), (prof["mean"] + prof["sem"]).max())
        ax.set_ylim(0, 1.25 * hi)  # headroom for the legend
        ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)


def fmt_p(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def save(fig, name: str):
    os.makedirs(os.path.join(HERE, "plots"), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, "plots", f"{name}.{ext}"), dpi=300)
    plt.close(fig)


def plot(res: pd.DataFrame, prof: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    p = res.query("story == 'Pooled' and contrast == 'boundary'")["p_shift"].item()
    plot_profile(ax, prof[prof["story"] == "Pooled"], f"Recall around event boundaries ({fmt_p(p)})")
    ax.set_xlabel("Sentence offset from event boundary")
    ax.set_ylabel("Recall probability")
    fig.tight_layout()
    save(fig, "boundary_recall")

    fig, axes = plt.subplots(1, len(ALL_STORIES), figsize=(17, 3.6), sharey=True)
    for i, (ax, story) in enumerate(zip(axes, ALL_STORIES)):
        p = res.query("story == @story and contrast == 'boundary'")["p_shift"].item()
        plot_profile(ax, prof[prof["story"] == story], f"{story.replace('_', ' ')}\n{fmt_p(p)}", legend=False)
        ax.set_xlabel("Offset from boundary")
    by_story = prof[prof["story"] != "Pooled"]
    axes[0].set_ylim(0, 1.05 * max(by_story["null_hi"].max(), (by_story["mean"] + by_story["sem"]).max()))
    axes[0].set_ylabel("Recall probability")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9, loc="upper right", ncol=2)
    fig.suptitle("Recall around event boundaries by story", color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "boundary_recall_by_story")


def main():
    if not (os.path.exists(RESULTS_CSV) and os.path.exists(PROFILE_CSV)):
        res, prof = run()
        res.to_csv(RESULTS_CSV, index=False)
        prof.to_csv(PROFILE_CSV, index=False)
    res, prof = pd.read_csv(RESULTS_CSV), pd.read_csv(PROFILE_CSV)
    print(res.pivot(index="story", columns="contrast", values=["diff", "p_shift"]).round(3).to_string())
    print(prof[prof["story"] == "Pooled"].round(3).to_string(index=False))
    plot(res, prof)


if __name__ == "__main__":
    main()
