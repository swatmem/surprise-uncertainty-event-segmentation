"""Build Fig5D_Alt.csv, its principal-component scores and loadings from the per-token measures tables.

The PCA in Figure 5D operates on one row per button-press (BPP) boundary
sentence, holding the max of each prediction measure over that sentence's
tokens. Those per-token measures already live in

    revision/token_measures/<story>.csv

so this script derives Fig5D from them rather than re-reading the prediction
pickles. The token tables carry `bpp_event_index`, which is each boundary
sentence's row position within its narrative's block of Fig5D, so the reduction
is a groupby.

Outputs (revision/):
    Fig5D_Alt.csv                           - one row per BPP boundary sentence (columns below)
    Fig5D_Alt_PrincipalComponentSpace.csv   - PC1-PC3 scores, one row per Fig5D_Alt.csv row
    Fig5D_Alt_PC_loadings.csv               - each measure's loading on each PC and the variance explained
    Fig5D_Alt_PC_multiscale.xlsx            - PC scores at BPP boundary counts k = 10, 20, 30, 40 and
                                              at the word level, one sheet each (columns below)

PCA_FIT selects what the PCA is fit on:
    "boundary"  - the three measures z-scored across all boundary sentences (pooled
                  over narratives), as in the published analysis.
    "words"     - the three measures over every word of the five narratives, each
                  z-scored with its word-level mean and SD; each boundary sentence's
                  row is standardized with the same mean and SD and projected onto
                  those components.
Each component's sign is fixed so it reads the same way across drifts and reruns:
surprisal loads positively on PC1, Bayesian surprise on PC2 and entropy on PC3.

Fig5D_Alt.csv columns:
    narrative              - story label, e.g. "Scenario 49"
    sentence_index         - the boundary sentence this row summarises
                             (0-based within the narrative)
    Surprisal              - max surprisal over the sentence's tokens
    Entropy                - max entropy
    Bayesian Surprise      - max Bayesian surprise
    recall_perf_all        - logit mean recall performance, all participants
    recall_perf_anyorder   - logit mean recall performance, free recall
    recall_perf_inorder    - logit mean recall performance, serial recall

Fig5D_Alt_PC_multiscale.xlsx projects other units onto the same components (same
standardization mean and SD, same sign-anchored loadings) as Fig5D_Alt_PC_loadings.csv,
so every row is read on the standard PC axes. Sheets "k=10", "k=20", "k=30", "k=40"
have one row per boundary sentence; sheet "word" has one row per word. Columns:
    narrative              - story label
    sentence_index         - the boundary sentence (k sheets) or the word's sentence (word sheet)
    word_index             - 0-based word position within the narrative (word sheet only)
    word                   - the word (word sheet only)
    Surprisal, Entropy, Bayesian Surprise
                           - max over the boundary sentence's tokens (k sheets) or the word's value
    Principal Component 1-3
                           - PC scores
For each k, boundaries are chosen exactly as for Fig5D_Alt.csv with k in place of the
HMM-optimized K: the top-k local maxima of button_press_prop (find_peaks with the
count-mode minimum spacing), mapped to their sentences, deduplicated, with sentence 0
always included as the first event onset. Peaks sharing a sentence collapse, so a story
can have fewer than k boundary sentences. Recall performance is defined only for the
standard events, so the multiscale file carries no recall columns.

The measure columns are the transient-increase (TSI) values carried by the token
tables, matching what the published analysis used. `narrative` and
`sentence_index` are additions over the original file, which had no row labels.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.special import logit
from sklearn.decomposition import PCA

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT)

from ButtonPress.BP_Word_align.event_boundary_extraction import TOKENS_PER_SENTENCE_ONE_SIDE
from Constants import ALL_STORIES, ONLINE_EXP_VERSIONS_ALL, TOKEN_MEASURES_PATH
from Semantics.topic_model.subject_event_recall import calc_mean_recall_perf

TOKEN_DIR = os.path.join(ROOT, TOKEN_MEASURES_PATH)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.join(HERE, "Fig5D_Alt.csv")
PC_PATH = os.path.join(HERE, "Fig5D_Alt_PrincipalComponentSpace.csv")
LOADINGS_PATH = os.path.join(HERE, "Fig5D_Alt_PC_loadings.csv")
MULTISCALE_PATH = os.path.join(HERE, "Fig5D_Alt_PC_multiscale.xlsx")
# BPP boundary counts for the multiscale PC table.
K_VALUES = (10, 20, 30, 40)
# What the PCA is fit on: "boundary" (boundary sentences) or "words" (every word).
PCA_FIT = "boundary"
# Measure whose loading is made positive on each component (fixes the arbitrary PCA sign).
PC_SIGN_ANCHOR = ["Surprisal", "Bayesian Surprise", "Entropy"]

# Token-table column -> Fig5D column.
MEASURE_COLS = {
    "surprisal": "Surprisal",
    "entropy": "Entropy",
    "bayesian_surprise": "Bayesian Surprise",
}


def story_label(story: str) -> str:
    """'Scenario_49' -> 'Scenario 49'."""
    return story.replace("_", " ")


def boundary_measures(story: str) -> pd.DataFrame:
    """Max of each measure over every BPP boundary sentence, in Fig5D row order.

    Rows are ordered by bpp_event_index, which is the position the original
    pipeline wrote them in, so the result lines up with that story's block of
    the published file.
    """
    df = pd.read_csv(os.path.join(TOKEN_DIR, f"{story}.csv"))

    # A BPP event begins at its boundary sentence, and Fig5D summarises that
    # boundary sentence alone -- not the whole event -- so reduce over the first
    # sentence of each event.
    first_sent = df.groupby("bpp_event_index")["sentence_index"].transform("min")
    bounds = df[df.sentence_index == first_sent]

    grouped = bounds.groupby("bpp_event_index")
    out = grouped[list(MEASURE_COLS)].max().rename(columns=MEASURE_COLS)
    # Every token of a sentence shares its sentence_index, so first() is exact.
    out.insert(0, "sentence_index", grouped["sentence_index"].first())
    out.insert(0, "narrative", story_label(story))

    # bpp_event_index is a contiguous 0..n-1 range; sorting it puts the rows in
    # the same order the original pipeline emitted them.
    out = out.sort_index()
    expected = list(range(len(out)))
    assert list(out.index) == expected, f"non-contiguous bpp_event_index in {story}"
    return out.reset_index(drop=True)


def recall_performance(story: str) -> pd.DataFrame:
    """Logit mean recall performance per event, one column per experiment version."""
    cols = {}
    for version in ONLINE_EXP_VERSIONS_ALL:
        perf, _ = calc_mean_recall_perf(story, version=version)
        cols[f"recall_perf_{version}"] = logit(perf)
    return pd.DataFrame(cols)


def build() -> pd.DataFrame:
    blocks = []
    for story in ALL_STORIES:
        measures = boundary_measures(story)
        recall = recall_performance(story)
        assert len(measures) == len(recall), (
            f"{story}: {len(measures)} boundary sentences but "
            f"{len(recall)} recall values"
        )
        blocks.append(pd.concat([measures, recall], axis=1))
    return pd.concat(blocks, ignore_index=True)


def word_measures() -> pd.DataFrame:
    """Every word's measures across the five narratives, with Fig5D column names."""
    return pd.concat(
        [pd.read_csv(os.path.join(TOKEN_DIR, f"{story}.csv"))[list(MEASURE_COLS)] for story in ALL_STORIES],
        ignore_index=True,
    ).rename(columns=MEASURE_COLS)


MEASURES = list(MEASURE_COLS.values())
PC_NAMES = [f"Principal Component {i + 1}" for i in range(len(MEASURES))]


class PCSpace:
    """A PCA with sign-anchored components and the standardization it was fit with.

    fit_on="boundary" fits on the boundary sentences in df; fit_on="words" fits on every
    word. Either way, project() places any rows of measures on the same axes.
    """
    def __init__(self, df: pd.DataFrame, fit_on: str = PCA_FIT) -> None:
        if fit_on == "boundary":
            W = df[MEASURES].to_numpy()
        elif fit_on == "words":
            W = word_measures()[MEASURES].to_numpy()
        else:
            raise ValueError(f"unknown PCA fit: {fit_on!r}")
        self.mean, self.sd = W.mean(0), W.std(0, ddof=1)
        self.pca = PCA().fit((W - self.mean) / self.sd)
        self.signs = np.array([np.sign(self.pca.components_[i, MEASURES.index(a)]) for i, a in enumerate(PC_SIGN_ANCHOR)])
        self.components = self.pca.components_ * self.signs[:, None]
        self.explained = self.pca.explained_variance_ratio_

    def project(self, rows: pd.DataFrame) -> pd.DataFrame:
        """PC scores of rows (which hold the Fig5D measure columns), same index as rows."""
        Z = (rows[MEASURES].to_numpy() - self.mean) / self.sd
        return pd.DataFrame(self.pca.transform(Z) * self.signs, columns=PC_NAMES, index=rows.index)

    def loadings(self) -> pd.DataFrame:
        table = pd.DataFrame(self.components.T, index=MEASURES, columns=PC_NAMES)
        table.loc["Variance explained"] = self.explained
        return table


def boundary_sentences_at_k(tokens: pd.DataFrame, k: int) -> np.ndarray:
    """Event-onset sentences from the top-k BPP local maxima, as for Fig5D but with k peaks.

    Same selection as count-mode extraction (find_peaks with the minimum spacing, ranked
    by height), run on the token table's button_press_prop so token indices line up.
    Sentence 0 is always the first onset; peaks sharing a sentence collapse.
    """
    bpp = tokens.button_press_prop.to_numpy()
    peaks, _ = find_peaks(bpp, distance=TOKENS_PER_SENTENCE_ONE_SIDE)
    top = peaks[np.argsort(bpp[peaks])[::-1][:k]]
    return np.union1d([0], tokens.sentence_index.to_numpy()[top])


def multiscale(space: PCSpace) -> dict[str, pd.DataFrame]:
    """PC scores per condition: each k in K_VALUES (one row per boundary sentence) and "word"."""
    blocks: dict[str, list[pd.DataFrame]] = {f"k={k}": [] for k in K_VALUES} | {"word": []}
    for story in ALL_STORIES:
        tokens = pd.read_csv(os.path.join(TOKEN_DIR, f"{story}.csv")).rename(columns=MEASURE_COLS)
        tokens["word_index"] = np.arange(len(tokens))
        sent_max = tokens.groupby("sentence_index")[MEASURES].max()
        for k in K_VALUES:
            rows = sent_max.loc[boundary_sentences_at_k(tokens, k)].reset_index()
            rows.insert(0, "narrative", story_label(story))
            blocks[f"k={k}"].append(rows)
        blocks["word"].append(tokens[["narrative", "sentence_index", "word_index", "word", *MEASURES]])
    sheets = {}
    for name, parts in blocks.items():
        rows = pd.concat(parts, ignore_index=True)
        sheets[name] = pd.concat([rows, space.project(rows)], axis=1)
    return sheets


def main():
    df = build()
    df.to_csv(OUT_PATH, index=False)
    space = PCSpace(df)
    print(f"PCA fit on: {PCA_FIT}")
    space.project(df).to_csv(PC_PATH, index=False)
    space.loadings().to_csv(LOADINGS_PATH)
    print(space.loadings().round(3).to_string())
    sheets = multiscale(space)
    with pd.ExcelWriter(MULTISCALE_PATH) as writer:
        for name, rows in sheets.items():
            rows.to_excel(writer, sheet_name=name, index=False)
    print(f"{MULTISCALE_PATH}: rows per narrative and sheet")
    print(pd.DataFrame({name: rows.groupby("narrative", sort=False).size() for name, rows in sheets.items()}).to_string())
    print(f"{OUT_PATH}: {df.shape[0]} rows x {df.shape[1]} columns")
    for story, block in df.groupby("narrative", sort=False):
        print(
            f"  {story}: {len(block)} boundary sentences "
            f"(sentence_index {block.sentence_index.min()}-{block.sentence_index.max()})"
        )


if __name__ == "__main__":
    main()
