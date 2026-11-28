"""Shared loading, result tables and plotting for the BRPE null figures.

The null distributions are computed in the original analysis scripts:
calc_group_BRPE_null_online (ButtonPress/BRPE/BRPE_analysis_online.py) for the online
experiment (Fig 2) and calc_group_BRPE_null (ButtonPress/BRPE/BRPE_analysis.py) for the
in-person experiment (Fig 4). This folder only runs them and plots the result. BRPE
uses W=50, ignore=True and the corrected (token-aligned) measures in
PRED_ERR_ALIGNED_RESULTS_PATH with TSI drift TSI_DRIFT (Constants.py). run_inperson_null
asserts that the null helper reproduces calc_group_BRPE's subject rows.

Each script saves a <name>_results.csv and plots from it; if the CSV exists the null is
not rerun, so delete it to recompute. Run the scripts from the GPredicT root
(Constants.py reads relative paths). Press words
are cached in .presses.pkl (online) and .presses_inperson.pkl next to this file; delete
them to rebuild.
"""
import os
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import stats

sys.path.append(".")
from ButtonPress.BRPE.BRPE_analysis import calc_group_BRPE, calc_group_BRPE_null, collect_presses, maxstat_pvalue
from ButtonPress.BRPE.BRPE_analysis_online import calc_group_BRPE_null_online, collect_presses_online
from Constants import (
    ALL_STORIES,
    MODEL_SIZE,
    MODEL_SORT,
    OFFLINE_EXP_EXCLUDE,
    OFFLINE_EXP_RANDOM_SEED_PATH,
    OFFLINE_SEG_DATA_PATH,
    OFFLINE_SUB_END,
    OFFLINE_SUB_START,
    ONLINE_NUM_SUB,
    ONLINE_SEG_DATA_PATH,
    ONLINE_SEG_EXCLUDE_BY_STORY,
    PEMs,
    PRED_ERR_ALIGNED_RESULTS_PATH,
    TSI_DRIFT,
    TIMESTAMP_PATH,
)

HERE = os.path.dirname(os.path.abspath(__file__))
PRESS_CACHE = os.path.join(HERE, ".presses.pkl")
PRESS_CACHE_INPERSON = os.path.join(HERE, ".presses_inperson.pkl")
TOKEN_MEASURES_PATH = os.path.join(HERE, "..", "token_measures")
PRED_PATH = os.path.join(PRED_ERR_ALIGNED_RESULTS_PATH, MODEL_SIZE)
W = 50
OFF = np.arange(-W, W + 1)
N_PERM = 10000
MAX_WORKERS = 8

COLOR, NULL, INK, INK2, REF = "#2a78d6", "#8a8984", "#0b0b0b", "#52514e", "#c9c8c2"


def presses() -> dict:
    if os.path.exists(PRESS_CACHE):
        with open(PRESS_CACHE, "rb") as f:
            return pickle.load(f)
    data = collect_presses_online(ALL_STORIES, ONLINE_SEG_EXCLUDE_BY_STORY, TIMESTAMP_PATH, ONLINE_SEG_DATA_PATH, PRED_PATH, MODEL_SORT)
    with open(PRESS_CACHE, "wb") as f:
        pickle.dump(data, f)
    return data


def sentence_final() -> dict:
    """Per story, True for the last word of each sentence (token_measures rows are in the measures' word space)."""
    out = {}
    for story in ALL_STORIES:
        sent = pd.read_csv(os.path.join(TOKEN_MEASURES_PATH, f"{story}.csv")).sentence_index.values
        out[story] = sent != np.r_[sent[1:], -1]
    return out


def run_null(null_type: str, **kwargs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Observed group mean BRPE, its SEM across participant rows and its null distribution."""
    rows, null = calc_group_BRPE_null_online(
        ALL_STORIES, presses(), ONLINE_NUM_SUB, PRED_PATH, MODEL_SORT,
        window=W, shift=TSI_DRIFT, null_type=null_type, n_perm=N_PERM, max_workers=MAX_WORKERS, **kwargs)
    return rows.mean(axis=0), stats.sem(rows, axis=0), null


def presses_inperson() -> list:
    if os.path.exists(PRESS_CACHE_INPERSON):
        with open(PRESS_CACHE_INPERSON, "rb") as f:
            return pickle.load(f)
    data = collect_presses(OFFLINE_SUB_START, OFFLINE_SUB_END, OFFLINE_EXP_EXCLUDE, TIMESTAMP_PATH, OFFLINE_SEG_DATA_PATH, PRED_PATH, MODEL_SORT)
    with open(PRESS_CACHE_INPERSON, "wb") as f:
        pickle.dump(data, f)
    return data


def run_inperson_null() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Observed in-person group mean BRPE, its SEM across subjects and its random null, checked against the subject BRPE behind Fig 4."""
    rows, null = calc_group_BRPE_null(presses_inperson(), PRED_PATH, MODEL_SORT, window=W, shift=TSI_DRIFT, n_perm=N_PERM, max_workers=MAX_WORKERS)
    _, _, sub_BRPE = calc_group_BRPE(
        OFFLINE_SUB_START, OFFLINE_SUB_END, OFFLINE_EXP_EXCLUDE, MODEL_SIZE, TIMESTAMP_PATH, OFFLINE_SEG_DATA_PATH,
        OFFLINE_EXP_RANDOM_SEED_PATH, PRED_PATH, MODEL_SORT, HERE, W, ignore=True, shift=TSI_DRIFT)
    keep = [i for i in range(len(sub_BRPE)) if OFFLINE_SUB_START + i not in OFFLINE_EXP_EXCLUDE]
    assert np.allclose(rows, sub_BRPE[keep]), "Observed BRPE does not reproduce the Fig 4 subject rows"
    return rows.mean(axis=0), stats.sem(rows, axis=0), null


def results_path(name: str) -> str:
    return os.path.join(HERE, f"{name}_results.csv")


def save_results(observed: np.ndarray, sem: np.ndarray, null: np.ndarray, p_max: np.ndarray, name: str, labels: list[str] = PEMs) -> None:
    """Per measure x position table with everything the plot needs, so figures can be redrawn without rerunning the null."""
    results = pd.DataFrame([
        {
            "measure": labels[j],
            "position": int(x),
            "observed": observed[j, k],
            "sem": sem[j, k],
            "null_mean": null[:, j, k].mean(),
            "null_2.5": np.percentile(null[:, j, k], 2.5),
            "null_97.5": np.percentile(null[:, j, k], 97.5),
            "p_maxstat": p_max[j, k],
        }
        for j in range(len(labels)) for k, x in enumerate(OFF)
    ])
    results.to_csv(results_path(name), index=False)
    for j, m in enumerate(labels):
        print(f"{m}: max-stat p < .05 at {OFF[p_max[j] < 0.05].tolist()}")


def plot(name: str, null_label: str, null_mean: bool = False, ylim=(-0.04, 0.09), labels: list[str] = PEMs) -> None:
    """Plot a saved results table: one panel per measure with observed BRPE +/- SEM, the null's 95% band and max-stat significant positions in a strip above.

    ylim is widened when the data (within the plotted +/-15 words) do not fit it.
    """
    results = pd.read_csv(results_path(name))
    shown = results[results.position.abs() <= 15]
    lo = min((shown.observed - shown["sem"]).min(), shown["null_2.5"].min())
    hi = max((shown.observed + shown["sem"]).max(), shown["null_97.5"].max())
    pad = 0.05 * (hi - lo)
    ylim = (min(ylim[0], lo - pad), max(ylim[1], hi + pad))
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK})
    span = ylim[1] - ylim[0]
    sig_y, top = ylim[1] + 0.05 * span, ylim[1] + 0.09 * span
    fig, axes = plt.subplots(1, len(labels), figsize=(13, 3.8), sharey=True)
    for j, ax in enumerate(axes):
        r = results[results.measure == labels[j]].sort_values("position")
        x = r["position"].values
        ax.axhline(0, color=REF, linewidth=1, zorder=1)
        ax.axvline(0, color=REF, linewidth=1, zorder=1)
        ax.fill_between(x, r["null_2.5"], r["null_97.5"], color=NULL, alpha=0.28, linewidth=0, zorder=2)
        if null_mean:
            ax.plot(x, r["null_mean"], color=NULL, linewidth=1.5, linestyle="--", zorder=2)
        ax.fill_between(x, r["observed"] - r["sem"], r["observed"] + r["sem"], color=COLOR, alpha=0.22, linewidth=0, zorder=3)
        ax.plot(x, r["observed"], color=COLOR, linewidth=2, zorder=4)
        # Each significant word covers [x - 0.5, x + 0.5]; contiguous runs merge into one bar
        sig = (r["p_maxstat"] < 0.05).values
        edges = np.diff(np.concatenate(([0], sig.astype(int), [0])))
        for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1):
            ax.hlines(sig_y, x[start] - 0.5, x[end] + 0.5, color=INK2, linewidth=4, zorder=3)
        ax.set_title(labels[j], fontsize=12)
        ax.set_xlim(-15, 15)
        ax.set_ylim(ylim[0], top)
        ax.set_xticks([-15, -10, -5, 0, 5, 10, 15])
        ax.set_xlabel("Word position relative to boundary")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=3)
    axes[0].set_ylabel("BRPE")
    handles = [Line2D([], [], color=COLOR, linewidth=2), plt.Rectangle((0, 0), 1, 1, color=COLOR, alpha=0.22, linewidth=0)]
    labels = ["Observed", "± SEM"]
    if null_mean:
        handles.append(Line2D([], [], color=NULL, linewidth=1.5, linestyle="--"))
        labels.append(f"{null_label} mean")
    handles += [plt.Rectangle((0, 0), 1, 1, color=NULL, alpha=0.28, linewidth=0), Line2D([], [], color=INK2, linewidth=4, solid_capstyle="butt")]
    labels += [f"{null_label} 95%", "Max-stat p < .05"]
    axes[0].legend(handles, labels, loc="upper left", bbox_to_anchor=(0, 0.9), frameon=False, fontsize=9, handlelength=1.6, labelcolor=INK2)
    fig.tight_layout()
    os.makedirs(os.path.join(HERE, "plots"), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, "plots", f"{name}.{ext}"), dpi=500)
