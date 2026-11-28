"""Does prediction error predict event boundaries beyond sentence position?

Boundaries cluster at sentence ends (revision/boundary_sentence_position), a cue to
segmentation that is already well known. This script asks whether the prediction
measures explain where boundaries fall once sentence position is accounted for.

Unit: every token of the five study narratives (TOKEN_MEASURES_PATH); outcome is
`event_boundary` (the top K-1 button-press peaks).

Position controls: sentence-final word, sentence-first word, relative position in
the sentence. Narrative fixed effects are included in the in-sample models.

Prediction measures (TSI values, z-scored across tokens) are entered in three
windows, because a press can land a word or two after the moment that triggered it:
    w0 - the token itself
    w3 - max over the token and the 2 preceding tokens
    w5 - max over the token and the 4 preceding tokens

For each window:
  1. in-sample logistic regression, position + narrative (+ each measure alone, + all
     three together), with a likelihood-ratio test for the added measures;
  2. leave-one-narrative-out cross-validated AUC: fit on four narratives, predict the
     fifth, for position-only vs position + all three measures (no narrative effects,
     since the held-out narrative has none).

The continuous button-press proportion as the outcome (more power than the 112
peaks): OLS with position + narrative controls and Newey-West standard errors, since
the signal is autocorrelated (about 0.18 at 10 tokens, near zero by 20, so 40 lags
is conservative); the R2 gained by adding the measures; and leave-one-narrative-out
R2, position-only vs position + all three measures.

Outputs (this folder):
    results_logit.csv  - odds ratios per SD, CIs, p and likelihood-ratio tests
    results_cv.csv     - held-out AUC per narrative and model
    results_bpp.csv    - continuous button-press models: betas, Newey-West SEs, R2 gain
    results_bpp_cv.csv - held-out R2 per narrative, position-only vs position + measures
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import chi2
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
REVISION = os.path.dirname(HERE)
ROOT = os.path.dirname(REVISION)
sys.path.append(ROOT)
os.chdir(ROOT)  # Constants.py opens files relative to the repository root
from Constants import TOKEN_MEASURES_PATH

MEASURES = ['surprisal', 'entropy', 'bayesian_surprise']
WINDOWS = {'w0': 1, 'w3': 3, 'w5': 5}
POSITION = 'is_final + is_first + rel_pos'
NW_LAGS = 40  # Newey-West lags (tokens); BPP autocorrelation is near zero by 20 tokens


def load_tokens() -> pd.DataFrame:
    """Token tables with sentence position and windowed, z-scored prediction measures."""
    paths = sorted(glob.glob(os.path.join(TOKEN_MEASURES_PATH, '*.csv')))
    t = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    g = t.groupby(['narrative', 'sentence_index'])
    t['pos_in_sent'] = g.cumcount()
    n = g['word'].transform('size')
    t['rel_pos'] = t['pos_in_sent'] / (n - 1).clip(lower=1)
    t['is_final'] = (t['pos_in_sent'] == n - 1).astype(int)
    t['is_first'] = (t['pos_in_sent'] == 0).astype(int)
    t['event_boundary'] = t['event_boundary'].astype(int)

    for w, k in WINDOWS.items():
        for m in MEASURES:
            x = t.groupby('narrative')[m].transform(lambda s: s.rolling(k, min_periods=1).max())
            t[f'{m}_{w}'] = (x - x.mean()) / x.std(ddof=0)
    return t


def _lr_test(full, reduced) -> tuple[float, int, float]:
    """Likelihood-ratio statistic, df and p for nested fitted models."""
    stat = 2 * (full.llf - reduced.llf)
    df = int(full.df_model - reduced.df_model)
    return stat, df, chi2.sf(stat, df)


def logit_models(t: pd.DataFrame) -> pd.DataFrame:
    """In-sample logistic regressions with position + narrative controls."""
    base = smf.logit(f'event_boundary ~ {POSITION} + C(narrative)', t).fit(disp=False)
    rows = []
    for w in WINDOWS:
        specs = [(m, [f'{m}_{w}']) for m in MEASURES] + [('all three', [f'{m}_{w}' for m in MEASURES])]
        for name, terms in specs:
            fit = smf.logit(f'event_boundary ~ {" + ".join(terms)} + {POSITION} + C(narrative)',
                            t).fit(disp=False)
            stat, df, p_lr = _lr_test(fit, base)
            ci = fit.conf_int()
            for term in terms:
                rows.append({'window': w, 'model': name, 'term': term.rsplit('_', 1)[0],
                             'odds_ratio_per_sd': np.exp(fit.params[term]),
                             'ci_low': np.exp(ci.loc[term, 0]), 'ci_high': np.exp(ci.loc[term, 1]),
                             'p': fit.pvalues[term], 'lr_chi2': stat, 'lr_df': df, 'lr_p': p_lr,
                             'pseudo_r2': fit.prsquared, 'pseudo_r2_position_only': base.prsquared})
    return pd.DataFrame(rows)


def cv_auc(t: pd.DataFrame) -> pd.DataFrame:
    """Leave-one-narrative-out AUC, position-only vs position + all three measures."""
    rows = []
    for w in WINDOWS:
        pe = ' + '.join(f'{m}_{w}' for m in MEASURES)
        for held in sorted(t['narrative'].unique()):
            train, test = t[t.narrative != held], t[t.narrative == held]
            for name, formula in [('position only', f'event_boundary ~ {POSITION}'),
                                  ('position + PE', f'event_boundary ~ {POSITION} + {pe}'),
                                  ('PE only', f'event_boundary ~ {pe}')]:
                fit = smf.logit(formula, train).fit(disp=False)
                rows.append({'window': w, 'held_out': held, 'model': name,
                             'auc': roc_auc_score(test['event_boundary'], fit.predict(test))})
    return pd.DataFrame(rows)


def _with_bpp_z(t: pd.DataFrame) -> pd.DataFrame:
    """Add the button-press proportion, z-scored across tokens."""
    return t.assign(bpp_z=(t.button_press_prop - t.button_press_prop.mean())
                    / t.button_press_prop.std(ddof=0))


def bpp_models(t: pd.DataFrame) -> pd.DataFrame:
    """Continuous button-press proportion: OLS with Newey-West SEs, position + narrative controls."""
    t = _with_bpp_z(t)
    r2_position = smf.ols(f'bpp_z ~ {POSITION} + C(narrative)', t).fit().rsquared
    rows = []
    for w in WINDOWS:
        terms = [f'{m}_{w}' for m in MEASURES]
        fit = smf.ols(f'bpp_z ~ {" + ".join(terms)} + {POSITION} + C(narrative)', t).fit(
            cov_type='HAC', cov_kwds={'maxlags': NW_LAGS})
        for term in terms:
            rows.append({'window': w, 'term': term.rsplit('_', 1)[0], 'beta_sd': fit.params[term],
                         'se_hac': fit.bse[term], 'p': fit.pvalues[term], 'r2': fit.rsquared,
                         'r2_position_only': r2_position, 'r2_gain': fit.rsquared - r2_position})
    return pd.DataFrame(rows)


def bpp_cv(t: pd.DataFrame) -> pd.DataFrame:
    """Leave-one-narrative-out R2 for the button-press proportion, with and without the measures."""
    t = _with_bpp_z(t)
    rows = []
    for w in WINDOWS:
        pe = ' + '.join(f'{m}_{w}' for m in MEASURES)
        for held in sorted(t['narrative'].unique()):
            train, test = t[t.narrative != held], t[t.narrative == held]
            row = {'window': w, 'held_out': held}
            for name, formula in [('r2_position_only', f'bpp_z ~ {POSITION}'),
                                  ('r2_position_pe', f'bpp_z ~ {POSITION} + {pe}')]:
                pred = smf.ols(formula, train).fit().predict(test)
                row[name] = 1 - ((test.bpp_z - pred) ** 2).sum() / ((test.bpp_z - test.bpp_z.mean()) ** 2).sum()
            row['gain'] = row['r2_position_pe'] - row['r2_position_only']
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    """Fit all models, print a summary and save the tables."""
    t = load_tokens()
    print(f'{len(t)} tokens, {int(t.event_boundary.sum())} boundaries')
    pd.set_option('display.width', 200)

    lg = logit_models(t)
    print('\n=== logistic regression: OR per SD, controlling for position + narrative ===')
    print(lg[['window', 'model', 'term', 'odds_ratio_per_sd', 'ci_low', 'ci_high', 'p', 'lr_chi2',
              'lr_df', 'lr_p', 'pseudo_r2', 'pseudo_r2_position_only']].round(4).to_string(index=False))

    cv = cv_auc(t)
    summ = cv.groupby(['window', 'model'])['auc'].agg(['mean', 'min', 'max']).round(3)
    print('\n=== leave-one-narrative-out AUC ===')
    print(summ.to_string())
    gain = cv.pivot_table(index=['window', 'held_out'], columns='model', values='auc')
    gain['gain'] = gain['position + PE'] - gain['position only']
    print('\nAUC gain from adding PE, per held-out narrative:')
    print(gain['gain'].unstack('window').round(3).to_string())

    bp = bpp_models(t)
    print(f'\n=== continuous button-press proportion (OLS, Newey-West SE, {NW_LAGS} lags) ===')
    print(bp.round(4).to_string(index=False))

    bcv = bpp_cv(t)
    print('\n=== button-press proportion: leave-one-narrative-out R2 ===')
    print(bcv.round(4).to_string(index=False))

    lg.to_csv(os.path.join(HERE, 'results_logit.csv'), index=False)
    cv.to_csv(os.path.join(HERE, 'results_cv.csv'), index=False)
    bp.to_csv(os.path.join(HERE, 'results_bpp.csv'), index=False)
    bcv.to_csv(os.path.join(HERE, 'results_bpp_cv.csv'), index=False)
    print(f'\nsaved results_logit.csv, results_cv.csv, results_bpp.csv and results_bpp_cv.csv in {HERE}')


if __name__ == '__main__':
    main()
