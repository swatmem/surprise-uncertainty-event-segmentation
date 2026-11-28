"""Shared data loading, BRPE arithmetic and plotting for the Pieman comparison figures.

BRPE follows the online analysis (ButtonPress/BRPE/BRPE_analysis_online.main_online):
window W=50 words each side, ignore=True (presses within W words of either end are
skipped), TSI drift TSI_DRIFT (Constants.py), each press marks only the word being spoken
(find_word_of_BP with side_interval=-1). brpe() reproduces calc_BRPE exactly and can
also restrict the analysis to a word span [a, b), with the measure mean taken over
that span. Measures are the token-aligned pickles (PRED_ERR_ALIGNED_RESULTS_PATH for
GPredicT, PieMan/derived/Prediction_Error/PredMeasureResults_aligned for Pieman).

Presses outside the speech span (e.g. after the last word, during trailing silence
in the audio file) match no word and are dropped, as in the PieMan pipeline.

Pieman data come from the PieMan repo, reached through the PieMan symlink at the
GPredicT root (PieMan/derived is produced by PieMan/pipeline).

Run the figure scripts from the GPredicT root (Constants.py reads relative paths).
The collected press words and measures are cached in .collected.pkl next to this file;
delete it to rebuild.
"""
import os
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.io

HERE = os.path.dirname(os.path.abspath(__file__))
REVISION = os.path.dirname(HERE)
ROOT = os.path.dirname(REVISION)
sys.path.append(ROOT)

from ButtonPress.BP_Word_align.button_press import find_word_of_BP
from ButtonPress.graphing.data_util import get_story_index_func, load_data
from Constants import (
    ALIGNER_PATH, ALL_STORIES, MODEL_SIZE, MODEL_SORT, ONLINE_EXP_INDEX_PATH, ONLINE_EXP_ORDER_PATH,
    ONLINE_SEG_DATA_PATH, ONLINE_SEG_EXCLUDE_BY_STORY, PEMs, PRED_ERR_ALIGNED_RESULTS_PATH, TIMESTAMP_PATH, TSI_DRIFT,
)

PIEMAN = os.path.join(ROOT, "PieMan")
PIEMAN_DERIVED = os.path.join(PIEMAN, "derived")
PIEMAN_PRESSES = os.path.join(PIEMAN, "kumar2023/button_press_proportion/individual_response_data/alldata_run1.mat")
PIEMAN_ALIGNER = os.path.join(PIEMAN_DERIVED, "ButtonPress/output/Male_PieMan_output.txt")
PRESS_RATE = 1000  # Kumar press arrays are 1 ms samples
CACHE = os.path.join(HERE, ".collected.pkl")
FIG_DIR = os.path.join(HERE, "plots")

W = 50
SHIFT = TSI_DRIFT
CHUNK = 955  # Pieman length in words
VOICES = ("Male", "Female")  # gender index 0, 1
COLORS = plt.cm.tab10.colors
X = np.arange(-W, W + 1)


def measures(pred_dir: str, story: str) -> tuple[list[np.ndarray], int]:
    """TSI Surprisal, Entropy, Bayesian Surprise as in calc_BRPE, and the measure length in words."""
    pred = pickle.load(open(os.path.join(pred_dir, f"{story}_{MODEL_SORT}.pickle"), "rb"))
    pred.calc_transient_increase(SHIFT)
    return [np.asarray(pred.Sur_tsi), np.asarray(pred.Ent_tsi[1:]), np.asarray(pred.KLD_tsi)], len(pred.Sur)


def in_speech(t: np.ndarray, ts) -> np.ndarray:
    return t[(t >= ts.wts["onset"][0]) & (t <= ts.wts["offset"][-1])]


def press_words(t: np.ndarray, ts, n_words: int) -> np.ndarray:
    """Measure indices of the words pressed (find_word_of_BP, side_interval=-1)."""
    if len(t) == 0:
        return np.array([], int)
    df = pd.DataFrame({"Trial": 0, "Time": t})
    return np.nonzero(find_word_of_BP(df, ts, 0, -1))[0] - (ts.count - n_words)


def _collect_gpredict(story: str) -> dict:
    get_trial = get_story_index_func(ONLINE_EXP_ORDER_PATH, ONLINE_EXP_INDEX_PATH, exp="online")
    tsl = pickle.load(open(os.path.join(TIMESTAMP_PATH, f"{story}_timestamp.pickle"), "rb"))
    meas, n_words = measures(os.path.join(PRED_ERR_ALIGNED_RESULTS_PATH, MODEL_SIZE), story)
    data = load_data(ONLINE_SEG_DATA_PATH, [story], exclude=ONLINE_SEG_EXCLUDE_BY_STORY, exp="online", override=True)
    subs = []
    for sub_num, df in data:
        trial, gender = get_trial(sub_num, story)
        t = in_speech(df.loc[df["Trial"] == trial, "Time"].to_numpy(), tsl[gender])
        subs.append(dict(times=t, gender=gender, idx=press_words(t, tsl[gender], n_words)))
    aligners = [os.path.join(ROOT, ALIGNER_PATH, f"{v}_{story}_output.txt") for v in VOICES]
    return dict(subs=subs, meas=meas, n_words=n_words, ts=tsl, aligners=aligners)


def _collect_pieman() -> dict:
    ts = pickle.load(open(os.path.join(PIEMAN_DERIVED, "ButtonPress/BP_Word_align/save/PieMan_timestamp.pickle"), "rb"))
    meas, n_words = measures(os.path.join(PIEMAN_DERIVED, "Prediction_Error/PredMeasureResults_aligned", MODEL_SIZE), "PieMan")
    subs = []
    for row in scipy.io.loadmat(PIEMAN_PRESSES)["alldata_run1"]:
        t = np.flatnonzero(np.diff(row.astype(int), prepend=0) == 1) / PRESS_RATE
        t = in_speech(t, ts[0])
        subs.append(dict(times=t, gender=0, idx=press_words(t, ts[0], n_words)))
    return dict(subs=subs, meas=meas, n_words=n_words, ts=ts, aligners=[PIEMAN_ALIGNER])


def collect() -> dict:
    """{story: dict(subs, meas, n_words, ts, aligners)} for the 5 GPredicT stories and "Pieman"."""
    if os.path.exists(CACHE):
        return pickle.load(open(CACHE, "rb"))
    out = {story: _collect_gpredict(story) for story in ALL_STORIES}
    out["Pieman"] = _collect_pieman()
    pickle.dump(out, open(CACHE, "wb"))
    return out


def brpe(idx: np.ndarray, meas: list[np.ndarray], a: int = 0, b: int | None = None) -> np.ndarray:
    """calc_BRPE (ignore=True) for one participant, restricted to words [a, b).

    A press on the first word maps to -1 (pre-story token offset); calc_BRPE counts it
    in the denominator but never windows it, so it is kept when a == 0.
    """
    b = len(meas[0]) if b is None else b
    keep = idx[((idx >= a) | (a == 0)) & (idx < b)] - a
    out = np.zeros((len(meas), 2 * W + 1))
    if len(keep) == 0:
        return out * np.nan
    for j, m in enumerate(meas):
        m = m[a:b]
        mu = m.mean()
        for i in keep:
            if W < i < len(m) - W:
                out[j] += m[i - W:i + W + 1] - mu
    return out / len(keep)


def group(idx_list: list[np.ndarray], meas: list[np.ndarray], a: int = 0, b: int | None = None) -> np.ndarray:
    """participants x measures x positions; participants without presses count as 0, as in the pipelines."""
    return np.nan_to_num(np.array([brpe(i, meas, a, b) for i in idx_list]))


def mean_sem(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return rows.mean(0), rows.std(0, ddof=1) / np.sqrt(len(rows))


def plot_grid(panels: list[tuple[str, np.ndarray]], title: str, name: str, ylims: list | None = None):
    """One column per (label, participant rows), one row per measure; saves plots/<name>.png and .pdf."""
    fig, axes = plt.subplots(3, len(panels), figsize=(22, 9), sharex=True, sharey="row")
    for c, (label, rows) in enumerate(panels):
        mean, sem = mean_sem(rows)
        for j in range(3):
            ax = axes[j, c]
            ax.axhline(0, color="k", lw=0.8); ax.axvline(0, color="gray", lw=0.5, ls=":")
            ax.fill_between(X, mean[j] - sem[j], mean[j] + sem[j], color=COLORS[j], alpha=0.3)
            ax.plot(X, mean[j], color=COLORS[j])
            if j == 0: ax.set_title(label)
            if c == 0: ax.set_ylabel(PEMs[j])
    for ax in axes[-1]: ax.set_xlabel("Word position")
    for j, ylim in enumerate(ylims or []):
        axes[j, 0].set_ylim(ylim)
    fig.suptitle(title)
    fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"{name}.{ext}"), dpi=200)
    plt.close(fig)


def label(story: str) -> str:
    return story.replace("_", " ")
