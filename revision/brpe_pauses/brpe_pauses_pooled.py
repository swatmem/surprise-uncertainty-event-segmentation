"""Online BRPE pooled over the 5 GPredicT stories, with all presses and with presses made during long pauses excluded.

One panel per measure (Surprisal, Entropy, Bayesian Surprise), both conditions on the same axes.
Pooling follows calc_group_BRPE_online: one row per participant x story, each story padded to
ONLINE_NUM_SUB rows with zeros, mean and SEM across all rows, so the "all presses" curve is the
observed curve of Fig 2 (revision/brpe_null/brpe_random_null_results.csv; checked in main()).

Pauses are as in revision/pieman_comparison/brpe_pauses.py: pause_intervals from the recording
each participant heard (aligner silences plus word time beyond 0.8 s, merged), kept if >= LONG_PAUSE.
Press words are found as in collect_presses_online (find_word_of_BP, side_interval=-1, no trimming to
the speech span), after dropping the presses inside pauses. Press times are cached in .press_times.pkl
next to this file; delete it to rebuild.

Run from the GPredicT root. Output: plots/brpe_pauses_pooled.png and .pdf
"""
import os
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.append(".")
sys.path.append("revision/pieman_comparison")

from ButtonPress.BP_Word_align.pauses import LONG_PAUSE, in_pause, pause_intervals
from ButtonPress.graphing.data_util import get_story_index_func, load_data
from common import ALL_STORIES, PEMs, VOICES, X, group, mean_sem, measures, press_words
from Constants import (
    ALIGNER_PATH, MODEL_SIZE, ONLINE_EXP_INDEX_PATH, ONLINE_EXP_ORDER_PATH, ONLINE_NUM_SUB, ONLINE_SEG_DATA_PATH,
    ONLINE_SEG_EXCLUDE_BY_STORY, PRED_ERR_ALIGNED_RESULTS_PATH, TIMESTAMP_PATH,
)

CACHE = "revision/brpe_pauses/.press_times.pkl"
FIG_DIR = "revision/brpe_pauses/plots"
NULL_RESULTS = "revision/brpe_null/brpe_random_null_results.csv"
XLIM = 15
INK, INK2, REF = "#0b0b0b", "#52514e", "#c9c8c2"
COLORS = ("#2a78d6", "#d9622b")


def collect() -> dict:
    """{story: dict(subs=[dict(times, gender)], meas, n_words, ts, pauses)}, participants in load order as in Fig 2."""
    if os.path.exists(CACHE):
        return pickle.load(open(CACHE, "rb"))
    get_trial = get_story_index_func(ONLINE_EXP_ORDER_PATH, ONLINE_EXP_INDEX_PATH, exp="online")
    out = {}
    for story in ALL_STORIES:
        ts = pickle.load(open(os.path.join(TIMESTAMP_PATH, f"{story}_timestamp.pickle"), "rb"))
        meas, n_words = measures(os.path.join(PRED_ERR_ALIGNED_RESULTS_PATH, MODEL_SIZE), story)
        subs = []
        for sub_num, df in load_data(ONLINE_SEG_DATA_PATH, [story], exclude=ONLINE_SEG_EXCLUDE_BY_STORY, exp="online", override=True):
            trial, gender = get_trial(sub_num, story)
            subs.append(dict(times=df.loc[df["Trial"] == trial, "Time"].to_numpy(), gender=gender))
        pauses = [pause_intervals(os.path.join(ALIGNER_PATH, f"{v}_{story}_output.txt"), LONG_PAUSE) for v in VOICES]
        out[story] = dict(subs=subs, meas=meas, n_words=n_words, ts=ts, pauses=pauses)
    pickle.dump(out, open(CACHE, "wb"))
    return out


def pooled_rows(data: dict, exclude_pauses: bool) -> tuple[np.ndarray, int, int]:
    """(stories*ONLINE_NUM_SUB) x measures x positions, plus the raw presses kept and in total."""
    rows, kept, total = [], 0, 0
    for story in ALL_STORIES:
        d = data[story]
        idx = []
        for sub in d["subs"]:
            t = sub["times"]
            if exclude_pauses:
                t = t[~in_pause(t, d["pauses"][sub["gender"]])]
            idx.append(press_words(t, d["ts"][sub["gender"]], d["n_words"]))
            kept, total = kept + len(t), total + len(sub["times"])
        r = group(idx, d["meas"])
        rows.append(np.concatenate([r, np.zeros((ONLINE_NUM_SUB - len(r),) + r.shape[1:])]))
    return np.concatenate(rows), kept, total


def plot(conds: list[tuple[str, np.ndarray]]) -> None:
    """One panel per measure, both conditions on the same axes; saves plots/brpe_pauses_pooled.png and .pdf."""
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(1, len(PEMs), figsize=(13, 4.2))
    for j, ax in enumerate(axes):
        ax.axhline(0, color=REF, lw=1, zorder=1)
        ax.axvline(0, color=REF, lw=1, zorder=1)
        for (lab, rows), c, ls in zip(conds, COLORS, ("-", "--")):
            mean, sem = mean_sem(rows)
            ax.fill_between(X, mean[j] - sem[j], mean[j] + sem[j], color=c, alpha=0.22, lw=0, zorder=2)
            ax.plot(X, mean[j], color=c, lw=2, ls=ls, label=lab, zorder=3)
        ax.set_xlim(-XLIM, XLIM)
        ax.set_xticks(range(-XLIM, XLIM + 1, 5))
        ax.set_xlabel("Word position relative to boundary")
        ax.set_title(PEMs[j], fontsize=12, color=INK)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("BRPE (mean ± SEM, 5 stories pooled)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=10, labelcolor=INK2)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    os.makedirs(FIG_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"brpe_pauses_pooled.{ext}"), dpi=300)
    plt.close(fig)


def main():
    data = collect()
    all_rows, n_all, _ = pooled_rows(data, False)
    excl_rows, n_kept, n_tot = pooled_rows(data, True)

    fig2 = pd.read_csv(NULL_RESULTS)
    for j, m in enumerate(PEMs):
        ref = fig2[fig2.measure == m].sort_values("position").observed.values
        assert np.allclose(all_rows.mean(0)[j], ref), f"All-presses curve does not reproduce Fig 2 for {m}"

    pct = (n_tot - n_kept) / n_tot * 100
    print(f"Presses: {n_tot}, in pauses >= {LONG_PAUSE:g} s: {n_tot - n_kept} ({pct:.1f}%)")
    w = np.abs(X) <= XLIM
    for j in range(len(PEMs)):
        a, e = all_rows.mean(0)[j], excl_rows.mean(0)[j]
        print(f"{PEMs[j]}: r(all, excl) over ±{XLIM} = {np.corrcoef(a[w], e[w])[0, 1]:.3f}, "
              f"peak all {a[w].max():.4f} at {X[w][a[w].argmax()]}, excl {e[w].max():.4f} at {X[w][e[w].argmax()]}")
    plot([(f"All presses (n = {n_all})", all_rows),
          (f"Presses in pauses ≥ {LONG_PAUSE:g} s removed (n = {n_kept}, {pct:.1f}% removed)", excl_rows)])


if __name__ == "__main__":
    main()
