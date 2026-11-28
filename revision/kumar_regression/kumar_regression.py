"""Kumar et al. (2023) regression analysis (their Table 1 and Figure 2) on Experiments 1 and 2.

Reproduces the pipeline of Kumar et al. (2023, Cognitive Science), Sections 2.8-2.10:
  - each prediction measure (surprisal, entropy, Bayesian surprise; the token-aligned
    measures in PRED_ERR_ALIGNED_RESULTS_PATH) in transient form
    (drift 0.03, 0.05, 0.10) and non-transient form,
  - LASSO on a trailing window of N words (N = 20, 50, 100, 150, 200) predicting the
    button-press proportion at the last word of the window,
  - leave-one-story-out nested cross-validation (outer fold: test story; inner folds:
    each remaining story as validation, the rest as training) selecting alpha,
  - Pearson r between predicted and actual BPP on the test story, averaged over stories,
  - null, one of two (chosen on the command line):
      swap (default): a story-swap null.
        Every story's BPP is paired with the measure of the story d positions later (d = 1..4,
        length-matched by align_story_length), the same nested pipeline is run, and the real
        per-story r are compared to the swapped ones with a one-sided Welch t-test.
      circular: Kumar's own null (their Section 2.9). Every story's measure is circularly shifted
        by the same k words (k = -500..500, k != 0; 1000 shifts, where Kumar used 8000), the same
        nested pipeline is run, and p is 1 minus the percentile of the real story-mean r among the
        1000 shifted story-mean r (the fraction of shifts with r >= the real r),
  - AIC = l * log(MSE) + 2 * (M + 1) per test story (l = test samples, M = N + 1 for
    transient measures, N for non-transient), averaged over stories.

The regression itself is nested_story_cross_val (defined below with its helpers); the rest of
this script sets up the configurations, the null, the table and the figures.

Run from the repository root:
    python revision/kumar_regression/kumar_regression.py            # story-swap null
    python revision/kumar_regression/kumar_regression.py circular   # circular-shift null
The regressions are saved to kumar_regression_results{,_circular}.csv (the circular null
distributions also to null_circular.npz); if the CSV exists, the script only replots from it.
Delete it to recompute. Outputs of the circular null carry a _circular suffix.
"""
import colorsys
import itertools
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy import stats
from sklearn.linear_model import lasso_path

sys.path.append(".")
from Constants import ALL_STORIES, MODEL_SIZE, MODEL_SORT, OFFLINE_BPP_PATH, ONLINE_BPP_PATH, PRED_ERR_ALIGNED_RESULTS_PATH
from Semantics.memory_regression.topic_regression import _prep_pred_errors


def construct1d(xarr: np.ndarray, yarr: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Constructs a feature matrix from a 1D array by taking consecutive n-length segments.

    Args:
        xarr (numpy.ndarray): 1D array to be transformed into a feature matrix.
        yarr (numpy.ndarray): 1D array of target values.
        n (int): Length of consecutive segments to be taken from xarr.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: A tuple containing the feature matrix with shape (xarr.shape[0]-n+1, n) and the corresponding target values.
    """
    if xarr.shape[0] < yarr.shape[0]:
        xarr = xarr[-yarr.shape[0]:]
    output = sliding_window_view(xarr.astype(float), n).copy()
    yarr = yarr[-output.shape[0]:]

    return output, yarr


def align_story_length(pred_errors: np.ndarray, story_length: int) -> np.ndarray:
    """Truncates the measure to story_length, or pads it by wrapping around to its start."""
    if pred_errors.shape[0] > story_length:
        return pred_errors[:story_length]
    else:
        dif = story_length - pred_errors.shape[0]
        return np.concatenate((pred_errors, pred_errors[:dif]), axis=0)


def reg_fit_path(x_train: np.ndarray, y_train: np.ndarray, alphas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Fits Lasso models with an intercept along a path of regularization strengths.

    Args:
        x_train (np.ndarray): The training data.
        y_train (np.ndarray): The target values for the training data.
        alphas (np.ndarray): The regularization strengths, in descending order.

    Returns:
        tuple[np.ndarray, np.ndarray]: Coefficients (alphas x features) and intercepts (alphas).
    """
    x_mean, y_mean = x_train.mean(axis=0), y_train.mean()
    _, coefs, _ = lasso_path(x_train - x_mean, y_train - y_mean, alphas=alphas, precompute=True, max_iter=10000)
    coefs = coefs.T
    return coefs, y_mean - coefs @ x_mean


def _path_scores(coefs: np.ndarray, intercepts: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pearson correlation (NaN for a constant prediction) and MSE of each model on the path."""
    preds = x @ coefs.T + intercepts
    pc = preds - preds.mean(axis=0)
    yc = y - y.mean()
    pss = np.einsum('ij,ij->j', pc, pc)
    with np.errstate(invalid='ignore', divide='ignore'):
        corr = np.where(np.ptp(preds, axis=0) > 0, (yc @ pc) / np.sqrt(pss * (yc @ yc)), np.nan)
    mse = np.mean((preds - y[:, None]) ** 2, axis=0)
    return corr, mse


def nested_story_cross_val(data: dict, alphas: np.ndarray) -> dict:
    """
    Leave-one-story-out nested cross-validation of a Lasso regression (Kumar et al., 2023).

    For each test story, every other story serves once as validation with the remaining stories as training;
    the alpha with the highest mean validation correlation is refit on all non-test stories and scored on the test story.

    Args:
        data (dict): story -> (feature matrix, labels), e.g. from construct1d.
        alphas (np.ndarray): Candidate regularization strengths, in descending order.

    Returns:
        dict: {'r', 'mse', 'n', 'alpha'}, each story -> test value.
    """
    stories = list(data)
    fits = {}

    def get(train):
        key = frozenset(train)
        if key not in fits:
            fits[key] = reg_fit_path(np.concatenate([data[s][0] for s in train]), np.concatenate([data[s][1] for s in train]), alphas)
        return fits[key]

    out = {'r': {}, 'mse': {}, 'n': {}, 'alpha': {}}
    for test in stories:
        rest = [s for s in stories if s != test]
        val_r = [np.nan_to_num(_path_scores(*get([s for s in rest if s != val]), *data[val])[0], nan=-np.inf) for val in rest]
        k = int(np.argmax(np.mean(val_r, axis=0)))
        coefs, intercepts = get(rest)
        r, mse = _path_scores(coefs[k:k + 1], intercepts[k:k + 1], *data[test])
        out['r'][test], out['mse'][test], out['n'][test], out['alpha'][test] = r[0], mse[0], len(data[test][1]), alphas[k]
    return out


HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "plots")

EXPERIMENTS = {"Exp1_online": ONLINE_BPP_PATH, "Exp2_inperson": OFFLINE_BPP_PATH}
MEASURES = {"Bayesian Surprise": 2, "Surprisal": 0, "Entropy": 1}  # Kumar Table 1 order -> _prep_pred_errors index
DRIFTS = [0.03, 0.05, 0.10, 0]  # 0 = non-transient
WINDOWS = [20, 50, 100, 150, 200]
ALPHAS = np.logspace(-1, -7, 19)  # descending, as lasso_path expects
SHIFTS = [k for k in range(-500, 501) if k]  # circular null, Kumar Section 2.9 (they used +-4000)
NULL_LABEL = {"swap": "story-swap null", "circular": "circular-shift null"}
MAX_WORKERS = os.cpu_count()


def load_predictors(exp: str, measure: str, drift: float) -> dict:
    """Per story, the measure and the BPP (construct1d aligns them at the end)."""
    out = {}
    for story in ALL_STORIES:
        with open(os.path.join(PRED_ERR_ALIGNED_RESULTS_PATH, MODEL_SIZE, f"{story}_{MODEL_SORT}.pickle"), "rb") as f:
            pred_errors = pickle.load(f)
        x = _prep_pred_errors(pred_errors, MEASURES[measure], drift)
        out[story] = (x, np.loadtxt(os.path.join(EXPERIMENTS[exp], f"{story}.txt")))
    return out


def swap_null(signals: dict, window: int, r_story: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Story-swap null: per-story r with each story's measure swapped for another's; one-sided Welch t-test."""
    null = []
    for d in range(1, len(ALL_STORIES)):
        swap = {s: ALL_STORIES[(i + d) % len(ALL_STORIES)] for i, s in enumerate(ALL_STORIES)}
        res = nested_story_cross_val({s: construct1d(align_story_length(signals[swap[s]][0], len(y)), y, window) for s, (_, y) in signals.items()}, ALPHAS)
        null += list(res["r"].values())
    null = np.array(null)
    p = stats.ttest_ind(r_story[~np.isnan(r_story)], null[~np.isnan(null)], equal_var=False, alternative="greater").pvalue
    return np.nanmean(null), p, null


def circular_null(signals: dict, window: int, r_story: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Kumar's circular-shift null: story-mean r with every measure rolled by k words; p = 1 - percentile of the real r."""
    null = np.array([np.nanmean(list(nested_story_cross_val({s: construct1d(np.roll(x, k), y, window) for s, (x, y) in signals.items()}, ALPHAS)["r"].values())) for k in SHIFTS])
    return np.nanmean(null), np.mean(null >= np.nanmean(r_story)), null


def run_config(args: tuple) -> dict:
    exp, measure, drift, window, null_type = args
    signals = load_predictors(exp, measure, drift)

    real = nested_story_cross_val({s: construct1d(x, y, window) for s, (x, y) in signals.items()}, ALPHAS)
    n_params = window + (1 if drift else 0)
    aic = [real["n"][s] * np.log(real["mse"][s]) + 2 * (n_params + 1) for s in ALL_STORIES]

    r_story = np.array([real["r"][s] for s in ALL_STORIES])
    null_r, p, null = {"swap": swap_null, "circular": circular_null}[null_type](signals, window, r_story)
    row = {
        "experiment": exp, "measure": measure, "drift": str(drift or "NT"), "window": window,
        "r": np.nanmean(r_story), "null_r": null_r, "p": p, "aic": np.mean(aic),
    }
    for j, s in enumerate(ALL_STORIES):
        row[f"r_{s}"] = r_story[j]
        row[f"alpha_{s}"] = real["alpha"][s]
    print(f"{exp} {measure} {row['drift']} {window}: r = {row['r']:.3f}, null r = {row['null_r']:.3f}, p = {row['p']:.3g}, AIC = {row['aic']:.1f}", flush=True)
    return row | {"null": null}


def _desaturate(color: str, prop: float = 0.75) -> tuple:
    """Scale HLS saturation, as seaborn's barplot does by default (saturation=0.75)."""
    h, l, s = colorsys.rgb_to_hls(*matplotlib.colors.to_rgb(color))
    return colorsys.hls_to_rgb(h, l, s * prop)


# Kumar Fig. 2: ggplot palette at seaborn's bar saturation
MEASURE_COLORS = {m: _desaturate(c) for m, c in {"Bayesian Surprise": "#E24A33", "Surprisal": "#348ABD", "Entropy": "#988ED5"}.items()}
TABLE_NAMES = {"Bayesian Surprise": "Bayesian surprise", "Surprisal": "Surprisal", "Entropy": "Entropy"}  # Kumar Table 1
DRIFT_LABELS = {"0.03": "Drift = 0.03", "0.05": "Drift = 0.05", "0.1": "Drift = 0.10", "NT": "Non-Transient"}


def stat_column(null_type: str) -> tuple[str, callable, callable]:
    """Header, formatter and significance test of the second column of each drift pair.
    Circular null: Kumar's percentile (100 * (1 - p)), bold at >= 95. Swap null: the t-test p, bold at < .05."""
    if null_type == "circular":
        return "%", lambda p: f"{100 * (1 - p):.1f}", lambda p: 100 * (1 - p) >= 95
    return "p", lambda p: "<0.001" if p < 0.001 else f"{p:.3f}", lambda p: p < 0.05


def table1(results: pd.DataFrame, exp: str, null_type: str) -> pd.DataFrame:
    """Kumar Table 1 layout: rows disfluency x regression window, columns drift x (Correlation, % or p)."""
    header, fmt, _ = stat_column(null_type)
    df = results[results.experiment == exp]
    cols = pd.MultiIndex.from_product([list(DRIFT_LABELS.values()), ["Correlation", header]])
    rows = pd.MultiIndex.from_product([list(TABLE_NAMES.values()), WINDOWS], names=["Disfluency", "Regression Window"])
    out = pd.DataFrame(index=rows, columns=cols, dtype=object)
    for _, r in df.iterrows():
        out.loc[(TABLE_NAMES[r.measure], r.window), (DRIFT_LABELS[r.drift], "Correlation")] = f"{round(r.r, 2) + 0:.2f}"
        out.loc[(TABLE_NAMES[r.measure], r.window), (DRIFT_LABELS[r.drift], header)] = fmt(r.p)
    return out


def figure2(results: pd.DataFrame, titles: dict) -> None:
    """Kumar Figure 2, experiments side by side: mean AIC per measure and drift, one panel per regression window.
    As in Kumar, each panel starts at its lowest AIC and has two ticks, the lowest AIC and that plus a common step."""
    suffix = {"0.03": "3", "0.05": "5", "0.1": "10", "NT": "NT"}
    combos = list(itertools.product(MEASURES, suffix))
    labels = [f"{m}{suffix[d]}" for m, d in combos]
    colors = [MEASURE_COLORS[m] for m, _ in combos]
    xs = np.arange(len(combos))

    with plt.style.context("ggplot"):
        fig, axes = plt.subplots(len(WINDOWS), len(titles), figsize=(4.2 * len(titles), 7.5), sharex=True, squeeze=False)
        for col, (exp, title) in zip(axes.T, titles.items()):
            df = results[results.experiment == exp]
            vals = {w: [df[(df.window == w) & (df.measure == m) & (df.drift == d)].aic.iloc[0] for m, d in combos] for w in WINDOWS}
            spread = max(max(v) - min(v) for v in vals.values())
            step = next(s for s in (5, 10, 20, 25, 50, 100, 200, 500, 1000) if spread <= 1.9 * s)
            for ax, w in zip(col, WINDOWS):
                lo = min(vals[w])
                ax.bar(xs, np.array(vals[w]) - lo, bottom=lo, color=colors, width=0.8, edgecolor="none")
                ax.set_ylim(lo, lo + 2 * step)
                ax.set_yticks([lo, lo + step])
                ax.set_yticklabels([f"{lo:.0f}", f"{lo + step:.0f}"])
                ax.grid(axis="x", visible=False)
                ax.set_xlim(-0.6, len(combos) - 0.4)
                ax.text(0.98, 0.93, f"RW = {w}", transform=ax.transAxes, ha="right", va="top", fontsize=9, color="#333333")
                ax.tick_params(length=0, labelsize=9)
            col[0].set_title(title, loc="left", fontsize=10)
            col[-1].set_xticks(xs)
            col[-1].set_xticklabels(labels, rotation=90, fontsize=9)
            col[-1].set_xlabel("Disfluency Measures", color="black", labelpad=12)
        axes[len(WINDOWS) // 2, 0].set_ylabel("Mean AIC", color="black", labelpad=10)
        fig.tight_layout(h_pad=0.4)
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(FIG_DIR, f"figure2_aic.{ext}"), dpi=300)
        plt.close(fig)


def figure_corr(results: pd.DataFrame, titles: dict, null_type: str, suffix: str) -> None:
    """Kumar Table 1 as a plot: test correlation by regression window in the Fig. 2 measure colors, filled where significant."""
    _, _, is_sig = stat_column(null_type)
    drift_style = {"0.03": (0.4, "-"), "0.05": (0.65, "-"), "0.1": (1.0, "-"), "NT": (1.0, "--")}
    with plt.style.context("ggplot"):
        fig, axes = plt.subplots(len(titles), len(MEASURES), figsize=(10, 3.2 * len(titles)), sharex=True, sharey=True, squeeze=False)
        for row, (exp, title) in zip(axes, titles.items()):
            for ax, m in zip(row, MEASURES):
                c = MEASURE_COLORS[m]
                sub = results[(results.experiment == exp) & (results.measure == m)]
                for d, (alpha, ls) in drift_style.items():
                    ds = sub[sub.drift == d].sort_values("window")
                    sig = ds.p.map(is_sig).to_numpy(bool)
                    ax.plot(ds.window, ds.r, color=c, alpha=alpha, lw=2, ls=ls)
                    ax.scatter(ds.window[sig], ds.r[sig], color=c, alpha=alpha, s=36, zorder=3)
                    ax.scatter(ds.window[~sig], ds.r[~sig], facecolor="white", edgecolor=c, alpha=alpha, lw=1.5, s=36, zorder=3)
                ax.axhline(0, color="#999999", lw=1, zorder=1)
                ax.set_title(f"{title}: {m}", fontsize=9)
                ax.tick_params(labelsize=8)
            row[0].set_ylabel("Correlation (predicted vs. actual BPP)", fontsize=8)
        for ax in axes[-1]:
            ax.set_xticks(WINDOWS)
            ax.set_xlabel("Regression window (words)", fontsize=8)
        handles = [plt.Line2D([], [], color="#555555", alpha=a, lw=2, ls=ls, label=DRIFT_LABELS[d]) for d, (a, ls) in drift_style.items()]
        sig_label = "Filled: percentile >= 95" if null_type == "circular" else "Filled: p < .05"
        axes[0, -1].legend(handles=handles, fontsize=7, frameon=False, title=f"{sig_label} vs. {NULL_LABEL[null_type]}", title_fontsize=7)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(FIG_DIR, f"table1_correlation{suffix}.{ext}"), dpi=300)
        plt.close(fig)


def figure_table(results: pd.DataFrame, titles: dict, null_type: str, suffix: str) -> None:
    """Kumar Table 1 (published layout), experiments side by side: Correlation and % (or p) per drift, bold where significant."""
    header, fmt, is_sig = stat_column(null_type)
    # column right edges in inches: disfluency label, regression window, then (Correlation, stat) per drift per experiment
    w_dis, w_rw, w_corr, w_stat, gap_pair, gap_exp = 1.45, 1.25, 0.95, 0.7, 0.15, 0.3
    x, cols = w_dis + w_rw, {}
    for exp in titles:
        x += gap_exp
        for d in DRIFT_LABELS:
            x += gap_pair
            cols[(exp, d)] = (x - 0.05, x + w_corr, x + w_corr + w_stat)  # (left edge, Correlation right, stat right)
            x += w_corr + w_stat
    width = x
    n_rows = len(MEASURES) * len(WINDOWS)
    row_h = 0.27
    height = row_h * (n_rows + 3.6)
    fig = plt.figure(figsize=(width + 0.2, height + 0.2))
    ax = fig.add_axes([0.1 / (width + 0.2), 0.1 / (height + 0.2), width / (width + 0.2), height / (height + 0.2)])
    ax.set_axis_off()
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    text = lambda x, y, s, **kw: ax.text(x, y, s, va="center", fontsize=10, **kw)
    hline = lambda y, x0=0, x1=width, lw=0.7: ax.plot([x0, x1], [y, y], color="black", lw=lw, solid_capstyle="butt")
    minus = lambda s: s.replace("-", "−")

    y = height
    hline(y, lw=1)
    y -= 0.6 * row_h
    for exp, title in titles.items():
        x0, x1 = cols[(exp, "0.03")][0], cols[(exp, "NT")][2]
        text((x0 + x1) / 2, y, title, ha="center")
        hline(y - 0.55 * row_h, x0, x1)
    y -= 1.1 * row_h
    for (exp, d), (x0, _, x1) in cols.items():
        text((x0 + x1) / 2, y, DRIFT_LABELS[d], ha="center")
        hline(y - 0.55 * row_h, x0, x1)
    y -= 1.1 * row_h
    text(0, y, "Disfluency", ha="left")
    text(w_dis + w_rw / 2, y, "Regression Window", ha="center")
    for _, xc, xs in cols.values():
        text(xc, y, "Correlation", ha="right")
        text(xs, y, header if header == "%" else "$p$", ha="right")
    hline(y - 0.55 * row_h)
    y -= 1.1 * row_h
    for m in MEASURES:
        for j, w in enumerate(WINDOWS):
            if j == 0:
                text(0, y, TABLE_NAMES[m], ha="left")
            text(w_dis + w_rw * 0.7, y, str(w), ha="right")
            for (exp, d), (_, xc, xs) in cols.items():
                r = results[(results.experiment == exp) & (results.measure == m) & (results.window == w) & (results.drift == d)].iloc[0]
                text(xc, y, minus(f"{round(r.r, 2) + 0:.2f}"), ha="right")
                text(xs, y, fmt(r.p), ha="right", fontweight="bold" if is_sig(r.p) else "normal")
            y -= row_h
    hline(y + 0.45 * row_h, lw=1)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"table1{suffix}.{ext}"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    null_type = sys.argv[1] if len(sys.argv) > 1 else "swap"
    if null_type not in NULL_LABEL:
        raise ValueError(f"null must be one of {list(NULL_LABEL)}, got {null_type!r}")
    suffix = "" if null_type == "swap" else f"_{null_type}"

    os.makedirs(FIG_DIR, exist_ok=True)
    results_path = os.path.join(HERE, f"kumar_regression_results{suffix}.csv")
    if os.path.exists(results_path):
        results = pd.read_csv(results_path, dtype={"drift": str})
    else:
        configs = [c + (null_type,) for c in itertools.product(EXPERIMENTS, MEASURES, DRIFTS, WINDOWS)]
        with ProcessPoolExecutor(MAX_WORKERS) as pool:
            rows = list(pool.map(run_config, configs))
        if null_type == "circular":
            np.savez_compressed(os.path.join(HERE, "null_circular.npz"), shifts=np.array(SHIFTS),
                                **{f"{r['experiment']}|{r['measure']}|{r['drift']}|{r['window']}": r["null"] for r in rows})
        results = pd.DataFrame([{k: v for k, v in r.items() if k != "null"} for r in rows])
        results.to_csv(results_path, index=False)

    titles = {"Exp1_online": "Experiment 1 (online)", "Exp2_inperson": "Experiment 2 (in-person)"}
    for exp in EXPERIMENTS:
        table1(results, exp, null_type).to_csv(os.path.join(HERE, f"table1_{exp}{suffix}.csv"))
    figure_table(results, titles, null_type, suffix)
    if null_type == "swap":  # AIC does not depend on the null
        figure2(results, titles)
    figure_corr(results, titles, null_type, suffix)
