"""
Reviewer response: continuous-PC logistic regression in place of the Figure 7 median splits.

Figure 7 splits event boundaries at the median of each principal component and
compares recall-transition probabilities between the low and high halves. A
reviewer noted that median splits discard information and cost statistical power,
and suggested instead regressing each recall transition on the continuous PC score,
giving one logistic regression beta per relative event lag per PC.

For every recall transition from event e0 to event e1, and every lag L in
[-LAG_RANGE, LAG_RANGE] (L != 0) whose candidate event e0 + L exists in the story,
one row is created with outcome y = 1 if e1 == e0 + L, else 0. Each lag is then
modelled separately as

    logit P(y = 1) = b0 + b_PC * PC_z + controls + story fixed effects

fitted with GEE (binomial, logit link) clustered on participant, so the standard
errors account for each participant contributing many transitions. PC scores are
z-scored across all events, so exp(b_PC) is the odds ratio per 1 SD.

The controls matter. PC1 (and weakly PC2) predict how often an event is recalled
at all (Figure 6C), so without them a positive beta at every lag mostly says
"memorable events are likelier transition targets", not anything about memory
organisation. The controlled model adds the overall recall rate (logit, z-scored)
of both the source and candidate events and the source event's serial position.
Note the recall-rate covariates are computed from the same recall data, which
makes this a conservative adjustment. The uncontrolled model is also saved.

Two anchors are reported, because the paper text and the Figure 7 code condition
on different events:
  - 'source': the PC score of the event just recalled (Event 0), as the text reads;
  - 'target': the PC score of the candidate event, which is how
    `calc_recall_lags_by_pems` assigns each transition to the low or high group.

Consecutive recalls of the same event (lag 0) are collapsed, matching Figure 7,
which zeroes the lag-0 bin before normalising.

Inputs (revision/), corrected token measures and event segmentation:
    Fig5D_Alt.csv                          - narrative and recall rate of each event
    Fig5D_Alt_PrincipalComponentSpace.csv  - sign-anchored PC scores, same row order
Outputs (this folder):
    results.csv  - beta, SE, CI, p and FDR q per model x anchor x PC x lag
    plots/fig7_PC_lag_logistic.[png|pdf]
"""

import os
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm  # type: ignore
import statsmodels.formula.api as smf  # type: ignore
from scipy import stats  # type: ignore
from statsmodels.stats.multitest import multipletests  # type: ignore

HERE = os.path.dirname(os.path.abspath(__file__))
REVISION = os.path.dirname(HERE)
ROOT = os.path.dirname(REVISION)
sys.path.append(ROOT)
from Constants import ALL_STORIES, ONLINE_EXP_VERSIONS
from Semantics.Preliminary.lag_analysis import calc_recall_lags_by_pems
from Semantics.topic_model.subject_event_recall import get_all_sub_events

PLOT_DIR = os.path.join(HERE, 'plots')
FIG5D_PATH = os.path.join(REVISION, 'Fig5D_Alt.csv')
PC_PATH = os.path.join(REVISION, 'Fig5D_Alt_PrincipalComponentSpace.csv')  # same row order
CONTROLS = 'rec_source + rec_target + pos_source'
LAG_RANGE = 10
PCS = ['PC1', 'PC2', 'PC3']
ANCHORS = ['source', 'target']
FDR_ALPHA = 0.05

# Black for the event just recalled, white for the event recalled next. Error bars on
# black bars are grey so the part of the interval inside the bar stays visible.
ANCHOR_COLORS = {'source': 'black', 'target': 'white'}
ERRORBAR_COLORS = {'source': '#9a9a9a', 'target': 'black'}
INK = '#33322e'
MUTED = '#6b6a63'
GRID = '#c9c8c0'


def _split_by_story(values: pd.DataFrame | pd.Series) -> dict[str, np.ndarray]:
    """
    Split an event table into per-story arrays, using Fig5D_Alt.csv's narrative column.

    Rows within each narrative are in event order, so position i is event i.
    """
    narrative = pd.read_csv(FIG5D_PATH)['narrative'].to_numpy()
    assert len(narrative) == len(values), f'{len(values)} rows vs {len(narrative)} in Fig5D_Alt.csv'
    return {story: values[narrative == story.replace('_', ' ')].to_numpy()
            for story in ALL_STORIES}


def load_pc_scores() -> dict[str, np.ndarray]:
    """
    Load the per-event PC scores and z-score each component across all events.

    Returns:
        dict[str, np.ndarray]: For each story, an (n_events, 3) array of z-scored
            PC1-PC3 scores, indexed by event number.
    """
    pc_df = pd.read_csv(PC_PATH).iloc[:, :3]
    return _split_by_story((pc_df - pc_df.mean()) / pc_df.std(ddof=0))


def load_event_recall() -> dict[str, np.ndarray]:
    """
    Load each event's overall recall rate (logit), z-scored across all events.

    Returns:
        dict[str, np.ndarray]: For each story, the z-scored recall rate per event.
    """
    recall = pd.read_csv(FIG5D_PATH)['recall_perf_all']
    return _split_by_story((recall - recall.mean()) / recall.std(ddof=0))


def _collapse_repeats(seq: np.ndarray) -> np.ndarray:
    """Drop consecutive recalls of the same event, leaving only between-event transitions."""
    seq = np.asarray(seq)
    if len(seq) == 0:
        return seq
    keep = np.insert(np.diff(seq) != 0, 0, True)
    return seq[keep]


def build_transition_table(pc_scores: dict[str, np.ndarray],
                           event_recall: dict[str, np.ndarray]) -> pd.DataFrame:
    """
    Expand every recall transition into one binary row per candidate lag.

    Args:
        pc_scores (dict[str, np.ndarray]): Output of `load_pc_scores`.
        event_recall (dict[str, np.ndarray]): Output of `load_event_recall`.

    Returns:
        pd.DataFrame: One row per (transition, candidate lag), with the outcome,
            the lag, the story, the participant id, the source and target PC
            scores for each component, and the control covariates.
    """
    lags = np.array([l for l in range(-LAG_RANGE, LAG_RANGE + 1) if l != 0])
    rows = []
    subject_id = 0
    for version in ONLINE_EXP_VERSIONS:
        for story in ALL_STORIES:
            pcs, rec = pc_scores[story], event_recall[story]
            n_events = len(pcs)
            for sequence in get_all_sub_events(story, version):
                seq = _collapse_repeats(sequence)
                for e0, e1 in zip(seq[:-1], seq[1:]):
                    candidates = e0 + lags
                    valid = (candidates >= 0) & (candidates < n_events)
                    for lag, cand in zip(lags[valid], candidates[valid]):
                        rows.append((subject_id, version, story, int(lag), int(cand == e1),
                                     *pcs[e0], *pcs[cand],
                                     rec[e0], rec[cand], e0 / (n_events - 1)))
                subject_id += 1

    columns = (['subject', 'version', 'story', 'lag', 'y']
               + [f'{pc}_source' for pc in PCS] + [f'{pc}_target' for pc in PCS]
               + ['rec_source', 'rec_target', 'pos_source'])
    return pd.DataFrame(rows, columns=columns)


def fit_lag_logistic(table: pd.DataFrame, controlled: bool = True) -> pd.DataFrame:
    """
    Fit one GEE logistic regression per PC, anchor and lag.

    Args:
        table (pd.DataFrame): Output of `build_transition_table`.
        controlled (bool, optional): Whether to include the memorability and
            serial position controls. Defaults to True.

    Returns:
        pd.DataFrame: Beta, standard error, z, p, odds ratio and 95% CI for each
            PC x anchor x lag, plus Benjamini-Hochberg q-values computed across
            all lags and PCs within each anchor.
    """
    covariates = f' + {CONTROLS}' if controlled else ''
    results = []
    for anchor in ANCHORS:
        for pc in PCS:
            predictor = f'{pc}_{anchor}'
            for lag, sub in table.groupby('lag'):
                sub = sub.sort_values('subject')
                model = smf.gee(f'y ~ {predictor}{covariates} + C(story)', groups='subject', data=sub,
                                family=sm.families.Binomial(),
                                cov_struct=sm.cov_struct.Independence())
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    fit = model.fit()
                beta, se = fit.params[predictor], fit.bse[predictor]
                results.append({
                    'model': 'controlled' if controlled else 'story_fe_only',
                    'anchor': anchor, 'pc': pc, 'lag': lag,
                    'beta': beta, 'se': se, 'z': beta / se, 'p': fit.pvalues[predictor],
                    'odds_ratio': np.exp(beta),
                    'ci_low': beta - 1.96 * se, 'ci_high': beta + 1.96 * se,
                    'n_rows': len(sub), 'n_transitions_at_lag': int(sub['y'].sum()),
                })
    res = pd.DataFrame(results)
    res['q_fdr'] = np.nan
    for anchor in ANCHORS:
        m = res['anchor'] == anchor
        res.loc[m, 'q_fdr'] = multipletests(res.loc[m, 'p'], method='fdr_bh')[1]
    return res


def median_split_reference(pc_scores: dict[str, np.ndarray],
                           lags: tuple[int, ...] = (-1, 1)) -> pd.DataFrame:
    """
    Recompute the Figure 7 median-split comparison for reference.

    Uses the original `calc_recall_lags_by_pems`: each transition is assigned to
    the low or high half by its destination event's PC score, split at the median
    within each story. Both recall versions are pooled, and high vs low transition
    probability is compared with a paired t-test across participants who
    contributed transitions to both halves.

    Args:
        pc_scores (dict[str, np.ndarray]): Output of `load_pc_scores`.
        lags (tuple[int, ...]): Relative lags to test.

    Returns:
        pd.DataFrame: t, df, p and Cohen's d (paired) for each PC and lag.
    """
    rows = []
    for k, pc in enumerate(PCS):
        low, high = [], []
        for version in ONLINE_EXP_VERSIONS:
            for story in ALL_STORIES:
                pem = pc_scores[story][:, k]
                med = np.median(pem)
                for sequence in get_all_sub_events(story, version):
                    with np.errstate(invalid='ignore', divide='ignore'):
                        lo, hi = calc_recall_lags_by_pems(np.asarray(sequence, int), pem, med, LAG_RANGE)
                    low.append(lo)
                    high.append(hi)
        low, high = np.vstack(low), np.vstack(high)
        for lag in lags:
            col = lag + LAG_RANGE + 1
            diff = high[:, col] - low[:, col]
            diff = diff[~np.isnan(diff)]
            t = stats.ttest_1samp(diff, 0)
            rows.append({'pc': pc, 'lag': lag, 't': t.statistic, 'df': len(diff) - 1,
                         'p': t.pvalue, 'd': diff.mean() / diff.std(ddof=1)})
    return pd.DataFrame(rows)


def plot_lag_betas(res: pd.DataFrame) -> plt.Figure:
    """
    Plot the logistic regression beta for each lag as bars, one panel per PC.

    Styled after Figure 7: the two anchors are drawn as touching bars at each lag,
    with black outlines and no gridlines. FDR-significant betas are marked with an
    asterisk.

    Args:
        res (pd.DataFrame): Output of `fit_lag_logistic`.

    Returns:
        plt.Figure: The figure.
    """
    fig, axes = plt.subplots(3, 1, figsize=(12, 9.5), sharex=True, sharey=True)
    bar_width = 0.42
    offsets = {'source': -bar_width / 2, 'target': bar_width / 2}
    labels = {'source': 'Event just recalled', 'target': 'Event recalled next'}
    lag_ticks = [l for l in range(-LAG_RANGE, LAG_RANGE + 1) if l != 0]

    for ax, pc in zip(axes, PCS):
        for anchor in ANCHORS:
            d = res[(res['pc'] == pc) & (res['anchor'] == anchor)].sort_values('lag')
            x = d['lag'].to_numpy() + offsets[anchor]
            beta = d['beta'].to_numpy()
            ax.bar(x, beta, width=bar_width, color=ANCHOR_COLORS[anchor],
                   edgecolor='black', linewidth=0.8, zorder=3)
            ax.errorbar(x, beta, yerr=[beta - d['ci_low'], d['ci_high'] - beta], fmt='none',
                        ecolor=ERRORBAR_COLORS[anchor], elinewidth=1, capsize=0, zorder=4)
            for xi, hi, lo, q in zip(x, d['ci_high'], d['ci_low'], d['q_fdr']):
                if q < FDR_ALPHA:
                    up = hi > 0
                    ax.text(xi, hi if up else lo, '*', ha='center', va='bottom' if up else 'top',
                            color='black', fontsize=14, fontweight='bold')
        ax.axhline(0, color='black', linewidth=1, zorder=5)
        ax.set_title(pc, color='black', fontsize=12, fontweight='bold', loc='left')
        ax.set_ylabel('Beta (log-odds / SD)', color='black')
        ax.set_xticks(lag_ticks)
        ax.set_xlim(-LAG_RANGE - 0.7, LAG_RANGE + 0.7)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(colors='black', labelsize=9)

    axes[-1].set_xlabel('Relative event lag', color='black')
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=ANCHOR_COLORS[a], edgecolor='black',
                             linewidth=0.8) for a in ANCHORS]
    fig.legend(handles, [labels[a] for a in ANCHORS], loc='upper right', frameon=False,
               fontsize=9, ncol=2)
    fig.text(0.01, 0.005, f'* FDR q < {FDR_ALPHA} (across lags and PCs, per anchor). '
             'Error bars: 95% CI, participant-clustered.', color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    return fig


def main() -> None:
    """Build the transition table, fit the models, compare with median splits, save outputs."""
    pc_scores = load_pc_scores()
    table = build_transition_table(pc_scores, load_event_recall())
    n_transitions = int(table['y'].sum())
    print(f'{table["subject"].nunique()} participants, {n_transitions} between-event '
          f'transitions within +/-{LAG_RANGE}, {len(table)} candidate rows')

    res = fit_lag_logistic(table, controlled=True)
    res_uncontrolled = fit_lag_logistic(table, controlled=False)

    pd.set_option('display.width', 160)
    for anchor in ANCHORS:
        print(f'\n=== controlled model, anchor = {anchor}: lags with FDR q < {FDR_ALPHA} ===')
        d = res[(res['anchor'] == anchor) & (res['q_fdr'] < FDR_ALPHA)]
        print(d[['pc', 'lag', 'beta', 'se', 'z', 'p', 'q_fdr', 'odds_ratio']]
              .round(4).to_string(index=False) if len(d) else '  none')

    print('\n=== lag -1 / +1: median split vs logistic (uncontrolled -> controlled) ===')
    ref = median_split_reference(pc_scores)
    for _, r in ref.iterrows():
        print(f'{r["pc"]} lag {int(r["lag"]):+d} | median split: t({int(r["df"])}) = '
              f'{r["t"]:.2f}, p = {r["p"]:.2g}, d = {r["d"]:.2f}')
        for anchor in ANCHORS:
            sel = lambda df: df[(df['anchor'] == anchor) & (df['pc'] == r['pc'])
                                & (df['lag'] == r['lag'])].iloc[0]
            u, c = sel(res_uncontrolled), sel(res)
            print(f'    {anchor:6s}: b = {u["beta"]:+.3f} (p = {u["p"]:.2g})  ->  '
                  f'b = {c["beta"]:+.3f} (p = {c["p"]:.2g}, q = {c["q_fdr"]:.2g})')

    os.makedirs(PLOT_DIR, exist_ok=True)
    pd.concat([res, res_uncontrolled]).to_csv(os.path.join(HERE, 'results.csv'), index=False)
    fig = plot_lag_betas(res)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(PLOT_DIR, f'fig7_PC_lag_logistic.{ext}'), dpi=300,
                    bbox_inches='tight', facecolor='white')
    print(f'\nsaved {HERE}/results.csv and plots/fig7_PC_lag_logistic.[png|pdf]')


if __name__ == '__main__':
    main()
    plt.show()
