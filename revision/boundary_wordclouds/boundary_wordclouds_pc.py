"""Content of event boundary sentences by principal component.

If boundary sentences are ranked by each principal component of the prediction
measures, do particular words, or particular types of words, tend to occur
in high- vs low-PC boundary sentences?

Units are the 111 boundary sentences in revision/Fig5D_Alt.csv (the first sentence
of each event), the same sentences on which the PCA is defined. PC scores come from
revision/Fig5D_Alt_PrincipalComponentSpace.csv (same row order), z-scored across the
111 sentences. With the corrected measures, PC1 loads on surprisal and entropy, PC2
on Bayesian surprise, and PC3 contrasts entropy with surprisal
(revision/Fig5D_Alt_PC_loadings.csv).

Two analyses:

  1. Word clouds, from every content word in the boundary sentences (stop words and
     single letters removed):
       weighted - word frequency, then frequency weighted by each PC. PC scores can be
         negative, so each sentence is weighted by its percentile rank on the PC
         ((rank - 0.5) / n, between 0 and 1); a shift to positive values would be
         dominated by PC2's single extreme low sentence and reproduce plain frequency.
       contrast - each word's summed z-scored PC: positive totals (orange) are words
         over-represented in high-PC sentences, negative totals (blue) in low-PC ones.

  2. Word types. For each sentence, the share of its words in each part of speech
     (spaCy tags from revision/boundary_proper_nouns/token_pos.csv; function words
     pooled), and its length. Each is regressed on each PC with narrative fixed
     effects (OLS, HC3 standard errors), with Benjamini-Hochberg FDR across all
     PC x word-type tests.

Outputs (this folder):
    pc_boundary_sentences.csv  - the 111 sentences: PC scores, z-scores, word-type
                                 shares and text
    pc_word_weights.csv        - per word: frequency, sentences/narratives it comes
                                 from, and its contrast score on each PC
    pc_cloud_words.csv         - the exact words drawn in each cloud, with rank and weight
    pc_word_types.csv          - the word-type regressions
    plots/wordclouds_pc_weighted.[png|pdf]
    plots/wordclouds_pc_contrast.[png|pdf]
"""
import glob
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from wordcloud import STOPWORDS, WordCloud

HERE = os.path.dirname(os.path.abspath(__file__))
REVISION = os.path.dirname(HERE)
ROOT = os.path.dirname(REVISION)
sys.path.append(ROOT)
from Constants import TOKEN_MEASURES_PATH

PLOT_DIR = os.path.join(HERE, 'plots')
MAX_WORDS = 200
SEED = 0
BOX_COLORS = {'weighted': '#555555', 'high': '#eb6834', 'low': '#2a78d6'}  # high = orange, low = blue

PCS = {'PC1': 'surprisal + entropy', 'PC2': 'Bayesian surprise', 'PC3': 'entropy − surprisal'}
FIG5D_PATH = os.path.join(REVISION, 'Fig5D_Alt.csv')
PC_PATH = os.path.join(REVISION, 'Fig5D_Alt_PrincipalComponentSpace.csv')
POS_PATH = os.path.join(REVISION, 'boundary_proper_nouns', 'token_pos.csv')

# Part-of-speech groups for the word-type analysis; the remaining tags are pooled as function words.
WORD_TYPES = {'noun': ['NOUN'], 'proper_noun': ['PROPN'], 'verb': ['VERB'], 'adjective': ['ADJ'],
              'adverb': ['ADV'], 'pronoun': ['PRON'], 'number': ['NUM'],
              'function_word': ['ADP', 'DET', 'AUX', 'CCONJ', 'SCONJ', 'PART']}


def load_tokens() -> pd.DataFrame:
    """All tokens of the five study narratives (TOKEN_MEASURES_PATH)."""
    paths = sorted(glob.glob(os.path.join(ROOT, TOKEN_MEASURES_PATH, '*.csv')))
    return pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)


def _clean(words: pd.Series) -> pd.Series:
    """Lowercase and keep letters and apostrophes."""
    return words.str.lower().str.replace(r"[^a-z']", '', regex=True)


def keep_words(words: pd.DataFrame) -> pd.DataFrame:
    """Drop empty strings, stop words (wordcloud.STOPWORDS) and single letters."""
    return words[(words.w.str.len() > 1) & ~words.w.isin(STOPWORDS)]


def cloud_selection(weights: pd.Series) -> pd.Series:
    """The words a cloud shows: the top MAX_WORDS positive weights."""
    return weights[weights > 0].nlargest(MAX_WORDS)


def _grey(*args, **kwargs) -> str:
    """Dark grey words of varying shade."""
    return f'hsl(0, 0%, {np.random.randint(10, 40)}%)'


def draw_cloud(ax, freqs: pd.Series, title: str, box_color: str) -> None:
    """Draw one word cloud of the top MAX_WORDS positive weights inside a coloured box."""
    freqs = cloud_selection(freqs)
    np.random.seed(SEED)
    cloud = WordCloud(width=1000, height=620, background_color='white', max_words=MAX_WORDS,
                      prefer_horizontal=0.85, random_state=SEED, color_func=_grey,
                      margin=3).generate_from_frequencies(freqs.to_dict())
    ax.imshow(cloud, interpolation='bilinear')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(box_color)
        spine.set_linewidth(5)
    ax.set_title(title, fontsize=15, pad=8)


def load_sentences() -> pd.DataFrame:
    """The 111 PC boundary sentences with z-scored PC scores, word-type shares and text."""
    sentences = pd.read_csv(FIG5D_PATH)[['narrative', 'sentence_index']]
    pcs = pd.read_csv(PC_PATH).iloc[:, :3].to_numpy()
    assert len(pcs) == len(sentences)
    for k, pc in enumerate(PCS):
        sentences[pc] = pcs[:, k]
        sentences[f'{pc}_z'] = (pcs[:, k] - pcs[:, k].mean()) / pcs[:, k].std()
        sentences[f'{pc}_pct'] = (pd.Series(pcs[:, k]).rank().to_numpy() - 0.5) / len(pcs)

    tokens = pd.read_csv(POS_PATH).merge(sentences[['narrative', 'sentence_index']])
    keys = ['narrative', 'sentence_index']
    shares = tokens.groupby(keys)['pos'].agg(
        **{name: (lambda s, tags=tags: s.isin(tags).mean()) for name, tags in WORD_TYPES.items()},
        n_words='size')
    text = tokens.groupby(keys)['surface'].agg(lambda s: ' '.join(s.astype(str))).rename('text')
    return sentences.merge(shares.reset_index()).merge(text.reset_index())


def sentence_words(sentences: pd.DataFrame) -> pd.DataFrame:
    """Content words of the boundary sentences, each carrying its sentence's PC z-scores."""
    tokens = load_tokens()[['narrative', 'sentence_index', 'word']]
    words = tokens.merge(sentences[['narrative', 'sentence_index',
                                    *[f'{pc}_{x}' for pc in PCS for x in ('z', 'pct')]]])
    words['w'] = _clean(words['word'])
    return keep_words(words)


def word_weights(words: pd.DataFrame) -> pd.DataFrame:
    """Per-word frequency, provenance, percentile-weighted frequency and contrast for each PC."""
    words = words.assign(sentence=words['narrative'] + ':' + words['sentence_index'].astype(str))
    return words.groupby('w').agg(
        frequency=('w', 'size'),
        n_sentences=('sentence', 'nunique'),
        n_narratives=('narrative', 'nunique'),
        narratives=('narrative', lambda x: '; '.join(sorted(set(x)))),
        **{f'weighted_{pc}': (f'{pc}_pct', 'sum') for pc in PCS},
        **{f'contrast_{pc}': (f'{pc}_z', 'sum') for pc in PCS},
    ).rename_axis('word')


def plot_weighted(weights: pd.DataFrame, n_sentences: int) -> plt.Figure:
    """Frequency and PC-weighted frequency clouds, 2 x 2."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5))
    panels = [('frequency', 'Word frequency (unweighted)')] + \
             [(f'weighted_{pc}', f'Weighted by {pc} ({meaning})') for pc, meaning in PCS.items()]
    for ax, (col, title) in zip(axes.flat, panels):
        draw_cloud(ax, weights[col], title, BOX_COLORS['weighted'])
    fig.suptitle(f'Event boundary sentences weighted by principal component (n = {n_sentences}): '
                 f'top {MAX_WORDS} words', fontsize=18)
    fig.tight_layout(h_pad=3, rect=(0, 0, 1, 0.975))
    return fig


def plot_contrast(weights: pd.DataFrame, n_sentences: int) -> plt.Figure:
    """High-PC (orange) vs low-PC (blue) clouds, one row per PC."""
    fig, axes = plt.subplots(3, 2, figsize=(16, 15.5))
    for row, (pc, meaning) in zip(axes, PCS.items()):
        score = weights[f'contrast_{pc}']
        draw_cloud(row[0], score, f'High {pc} ({meaning}) boundaries', BOX_COLORS['high'])
        draw_cloud(row[1], -score, f'Low {pc} ({meaning}) boundaries', BOX_COLORS['low'])
    fig.suptitle(f'Words over-represented in high- vs low-PC event boundary sentences '
                 f'(n = {n_sentences})', fontsize=18)
    fig.tight_layout(h_pad=3, rect=(0, 0, 1, 0.985))
    return fig


def word_type_models(sentences: pd.DataFrame) -> pd.DataFrame:
    """Regress each word-type share (and sentence length) on each PC, with narrative fixed effects."""
    rows = []
    for outcome in [*WORD_TYPES, 'n_words']:
        for pc in PCS:
            fit = smf.ols(f'{outcome} ~ {pc}_z + C(narrative)', sentences).fit(cov_type='HC3')
            term = f'{pc}_z'
            rows.append({'word_type': outcome, 'pc': pc, 'mean_share': sentences[outcome].mean(),
                         'beta_per_sd': fit.params[term], 'se': fit.bse[term], 'p': fit.pvalues[term]})
    res = pd.DataFrame(rows)
    res['q_fdr'] = multipletests(res['p'], method='fdr_bh')[1]
    return res


def main() -> None:
    """Build the PC word clouds and word-type tests, and save everything."""
    sentences = load_sentences()
    words = sentence_words(sentences)
    weights = word_weights(words)
    print(f'{len(sentences)} PC boundary sentences, {len(words)} content words, {len(weights)} unique')

    top_freq = set(weights.frequency.nlargest(50).index)
    for pc in PCS:
        top = weights[f'weighted_{pc}'].nlargest(50)
        print(f'{pc} weighted: top 10 {list(top.index[:10])}; '
              f'top-50 overlap with frequency = {len(top_freq & set(top.index))}/50')

    for pc, meaning in PCS.items():
        s = weights[f'contrast_{pc}']
        for side, top in [('high', s.nlargest(20)), ('low', (-s).nlargest(20))]:
            prov = weights.loc[top.index]
            print(f'\n{pc} ({meaning}) {side}: {list(top.index[:10])}')
            print(f'    top 20: {int((prov.n_sentences == 1).sum())} from one sentence, '
                  f'{int((prov.n_narratives == 1).sum())} from one narrative')

    wt = word_type_models(sentences)
    pd.set_option('display.width', 200)
    print('\n=== word-type share ~ PC + narrative (beta = change in share per SD of PC) ===')
    print(wt.round(4).to_string(index=False))

    os.makedirs(PLOT_DIR, exist_ok=True)
    sentences.to_csv(os.path.join(HERE, 'pc_boundary_sentences.csv'), index=False)
    weights.sort_values(['frequency', 'word'], ascending=[False, True]).to_csv(
        os.path.join(HERE, 'pc_word_weights.csv'))
    rows = []
    specs = [('frequency', weights['frequency'])] + [(f'weighted_{pc}', weights[f'weighted_{pc}']) for pc in PCS]
    for cloud, series in specs:
        top = cloud_selection(series)
        rows.append(pd.DataFrame({'cloud': cloud, 'rank': range(1, len(top) + 1),
                                  'word': top.index, 'weight': top.to_numpy()}))
    for pc in PCS:
        for side, series in [('high', weights[f'contrast_{pc}']), ('low', -weights[f'contrast_{pc}'])]:
            top = cloud_selection(series)
            rows.append(pd.DataFrame({'cloud': f'{side}_{pc}', 'rank': range(1, len(top) + 1),
                                      'word': top.index, 'weight': top.to_numpy()}))
    pd.concat(rows).to_csv(os.path.join(HERE, 'pc_cloud_words.csv'), index=False)
    wt.to_csv(os.path.join(HERE, 'pc_word_types.csv'), index=False)

    for kind, fig in [('weighted', plot_weighted(weights, len(sentences))),
                      ('contrast', plot_contrast(weights, len(sentences)))]:
        for ext in ('png', 'pdf'):
            fig.savefig(os.path.join(PLOT_DIR, f'wordclouds_pc_{kind}.{ext}'), dpi=200,
                        bbox_inches='tight', facecolor='white')
        plt.close(fig)
    print(f'\nsaved pc_*.csv and plots/wordclouds_pc_[weighted|contrast].[png|pdf] in {HERE}')


if __name__ == '__main__':
    main()
