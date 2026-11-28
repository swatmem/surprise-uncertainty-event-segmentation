"""
Build the per-token measures table.

Produces one N x 13 CSV per narrative in
    revision/token_measures/<story>.csv
(rows are tokens in narrative order).

Columns:
    1. word                  - the word text (audio-timestamp reference word)
    2. merged_subtokens      - the word's GPT-2 sub-tokens joined into one string,
                               punctuation and leading space included (e.g.
                               " PLEASANT,", " VALMONDE", " BABY.").
    3. subtokens             - the word's GPT-2 sub-tokens, punctuation included,
                               as a Python-list literal (e.g. "[' VAL', 'MOND', 'E']"
                               or "[' BABY', '.']"). This is exactly the group the
                               prediction pipeline merged into the word; see the
                               merge in Prediction_Error/prob_dist_preprocess.py
                               (each timestamp.match[i] is one word's sub-tokens).
    4. surprisal             - pred.Sur_tsi     (transient increase, see below)
    5. entropy               - pred.Ent_tsi[1:] (aligned to surprisal)
    6. bayesian_surprise     - pred.KLD_tsi
    7. narrative             - story label (e.g. "Scenario 49")
    8. button_press_prop     - button press proportion (across participants)
    9. sentence_index        - 0-based index of the sentence the token belongs to
                               (restarts at 0 for each narrative)
   10. event_boundary        - 1 if token is a classified event boundary else 0
   11. bpp_event_index       - 0-based index of the BEHAVIORAL (button-press)
                               event the token's sentence belongs to, restarting
                               at 0 for each narrative. Like hmm_event_index it
                               tiles every sentence, but the boundaries are the
                               BPP peaks the PCA was built from, not HMM
                               transitions. Event j is row j of this narrative's
                               block in Fig5D_Alt.csv.
   12. hmm_event_index       - 0-based index of the HMM event the token's
                               sentence belongs to (restarts at 0 for each
                               narrative, gap-free). Parallel to
                               sentence_index: every sentence has exactly one
                               event, and each event is a contiguous run of
                               sentences.
   13. pause_word            - 1 if the word is followed by a pause >= 1 s in
                               either recording, else 0 (see
                               ButtonPress/BP_Word_align/pauses.py)

Prediction measures are transient-increase (TSI) values (columns 4-6):
    They come from the token-aligned measures in PRED_ERR_ALIGNED_RESULTS_PATH
    (Constants.py): surprisal is -log P(word | all preceding words), entropy is the
    uncertainty of the prediction made just before the word, and Bayesian surprise
    is KL(prediction after the word || prediction before it). The original pickles
    in PRED_ERR_RESULTS_PATH were one to two words stale (Prediction_Error/
    prob_dist_preprocess.py loaded the first distribution twice and scored each word
    under the previous row).

    These columns hold pred.Sur_tsi / Ent_tsi / KLD_tsi, not the raw Sur / Ent /
    KLD. TransientSurprise (Prediction_Error/CalcPredMeasures.py) divides each
    value by an exponential moving average of the measure as of the PREVIOUS
    token, with drift=TSI_DRIFT (Constants.py, 0.1), giving a unitless ratio to recent local baseline:
    about 1.0 means typical for its neighborhood, 2.0 means twice the local
    average. This is normalization against a drifting baseline, not smoothing --
    the output is as noisy token-to-token as the raw signal.

    TSI is what every downstream analysis in this project uses. The original
    figures used drift=0.03 (Regression/cross_validation._prep_pred_errors default,
    BRPE_analysis_online tsi_shift); the revision/ analyses use TSI_DRIFT. Raw
    surprisal spans roughly 0-20 nats and is not comparable across contexts.

    KNOWN UPSTREAM BUG -- Semantics/memory_regression/topic_regression.
    extract_boundary_pem slices pem[start:end] using the token spans in
    token_map.json, which are REFERENCE-space indices, but the pem array it
    slices is in MEASURE space (shorter by `fix`, see Alignment below). Every
    sentence window is therefore shifted by fix, so Fig5D_Alt.csv was computed
    over slightly misaligned token spans. The columns here are aligned
    correctly; taking the max of a column over a boundary sentence's tokens
    reproduces the corrected value exactly (verified to 2e-16), which will
    differ slightly from the published Fig5D_Alt.csv numbers.

BPP event index (column 12) vs HMM event index (column 11):
    These answer different questions and are easy to confuse.

    bpp_event_index marks the BEHAVIORAL boundary sentences: the top-K
    button-press-proportion local maxima mapped to their sentences
    (model_optimization.adjust_bpp_models, stored in bpp_events.pkl). The HMM
    contributes only K, the event count; it does not place these boundaries.
    Taking the max of a measure column over one such sentence's tokens
    reproduces the matching row of Fig5D_Alt.csv exactly (verified 111/111).

    hmm_event_index is the HMM's OWN segmentation of the narrative, which tiles
    every sentence. Its event-onset sentences are a different, largely
    non-overlapping set: for Scenario_49 the BPP boundaries are sentences
    0, 4, 5, 6, 7, ... while the HMM onsets are 0, 2, 9, 15, 20, ... Both begin
    at sentence 0, which makes the first row appear to agree and the rest
    diverge. Use bpp_event_index for anything that must line up with the PCA.

HMM event index (column 11):
    Distinct from column 9. event_boundary is behavioral: single tokens that are
    local maxima of the button-press-proportion signal. This column is
    model-derived: the segmentation the fitted HMM imposes on the sentences.

    Source is the fitted HMM in Semantics/topic_model/results/<story>/
    story_events.pkl, whose second element (event_times) is a list of K
    (start, end) index pairs, one per event.

    Indexing the event (rather than flagging boundary sentences) makes event
    length, position within an event, and distance from event onset directly
    computable. Boundary sentences remain derivable: a sentence begins an HMM
    event exactly where hmm_event_index changes, e.g.
        sent = df.groupby('sentence_index').hmm_event_index.first()
        boundary_sentences = sent.index[sent != sent.shift()]

    IMPORTANT -- event_times is in WINDOW space, not sentence space. The topic
    model is fit on sliding windows built by topic_model.parse_window, which
    emits STORY_WINDOW - 1 ramp-up windows before one window per sentence, so
    story_model has len(sentences) + STORY_WINDOW - 1 rows. Converting to a
    sentence index requires subtracting that offset:
        sentence = window_index - (STORY_WINDOW - 1)
    Without this correction the indices overshoot the sentence list by
    STORY_WINDOW - 2 and silently mislabel late sentences. After correcting and
    clipping at 0, the events tile the sentence list exactly (first event starts
    at sentence 0, last ends at the final sentence).

    Note: the earliest events lie entirely within the ramp-up windows. An event
    whose clipped span ends before sentence 0 covers no sentence at all and is
    dropped; where two early events clip onto the same sentence, the later one
    wins. The surviving events are then renumbered from 0, so the number of
    events is slightly below K (e.g. No_Forwarding_Address K=22 -> 20 events).
    This is inherent to fitting on windows, not a bug; the script reports both
    counts, and the first event of each story therefore begins at sentence 0
    but absorbs the model's ramp-up region.

Pause word (column 13):
    Computed by ButtonPress/BP_Word_align/pauses.py from the raw P2FA output
    (ButtonPress/output/{Male,Female}_<story>_output.txt), where silences are
    explicit "sp" rows. Word time beyond 0.8 s also counts as pause, because
    P2FA sometimes stretches a word over a silence. The timestamp pickle absorbs
    each silence into the preceding word, so a press made during a pause is
    credited to that word; the pause is reported on the same word. The two
    recordings have different timing, so the flag is the union of both: set if
    either recording pauses >= 1 s after the word. 1 s isolates long pauses,
    because the AI voices almost never pause that long (male ~0.9 s, female
    ~0.5 s at punctuation).

Alignment check:
    check_alignment() runs on every story at build time and asserts that
    hmm_event_index lines up cleanly with sentence_index: constant within each
    sentence, one contiguous run per event, and 0-based gap-free ids. A build
    that violates any of these fails loudly rather than writing a subtly
    misaligned CSV.

Sentence indexing:
    The reference word list carries no punctuation, so sentence membership is
    recovered from the punctuated preprocessed transcript
    (ButtonPress/Transcripts/<story>-preprocessed.txt), whose tokens align 1:1
    with the reference word list. Sentence indices increment on each token
    ending in '.', '!' or '?'. Hyphen-split words (e.g. "half-processed" ->
    "HALF", "PROCESSED" in the reference list) are matched by merging adjacent
    reference tokens, so both pieces inherit the same sentence index.

Alignment (matches ButtonPress/BRPE/BRPE_analysis.calc_BRPE):
    The audio-timestamp word list and the button-press-proportion (BPP) array
    are the reference token space (length = len(Sur) + fix, fix in {1,2}).
    A measure value pv[k] corresponds to reference index k + fix.
    Event-boundary indices are indices into the BPP array.

Event-boundary derivation (matches the manuscript):
    Boundaries are the top-(K-1) local maxima of the BPP signal, where K is the
    HMM-optimized number of events for the story -- K events have K-1 internal
    boundaries. K is read from the fitted HMM (story_events.pkl:
    story_events.shape[0] == events_opt, the value that maximized the
    Wasserstein K-optimization in Semantics/topic_model/model_optimization.py):
        extract_event_boundaries('count', story, 'online', K - 1, discrete=True)
    i.e. count-mode with discrete NMS -- rank true local maxima
    (find_peaks(bpp, distance=8)) by BPP height and keep the top K-1.

    Note: the HMM (brainiak EventSegment) is used ONLY to set K; the boundaries
    themselves are behavioral (BPP local maxima), per the manuscript ("we then
    identified the corresponding K-1 local maxima from the button-press
    proportion timeseries... We defined these moments as the event boundaries").
    This replaces the earlier prominence-based selection, which returned a
    data-driven count that did not match the number of events in the paper.
"""
import os
import re
import sys
import pickle
import numpy as np
import pandas as pd

# Project root is two levels up from this file (Code/revision/token_measures).
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(ROOT)

from Constants import (
    ALL_STORIES,
    ALIGNER_PATH,
    TIMESTAMP_PATH,
    TRANSCRIPT_PATH,
    PRED_ERR_ALIGNED_RESULTS_PATH,
    TOPIC_MODEL_PATH,
    TSI_DRIFT,
    MODEL_SIZE,
    MODEL_SORT,
    STORY_WINDOW,
)
from ButtonPress.BP_Word_align.event_boundary_extraction import extract_event_boundaries
from ButtonPress.BP_Word_align.pauses import LONG_PAUSE, pause_after_words

ALIGNER_PATH = os.path.join(ROOT, ALIGNER_PATH)
BPP_DIR = os.path.join(ROOT, "ButtonPress/plots/Online/ButtonPressProportion")
OUT_DIR = os.path.join(ROOT, "revision/token_measures")
EXP = "online"  # experiment version whose BPP signal defines the boundaries
COLS = [
    "word",
    "merged_subtokens",
    "subtokens",
    "surprisal",
    "entropy",
    "bayesian_surprise",
    "narrative",
    "button_press_prop",
    "sentence_index",
    "event_boundary",
    "bpp_event_index",
    "hmm_event_index",
    "pause_word",
]
VOICES = ("Male", "Female")  # aligner file prefixes; index = gender in the timestamp pickle

# parse_window emits STORY_WINDOW - 1 ramp-up windows before the per-sentence
# windows, so window index w corresponds to sentence w - WINDOW_OFFSET.
WINDOW_OFFSET = STORY_WINDOW - 1


def story_label(story: str) -> str:
    """'Scenario_49' -> 'Scenario 49'."""
    return story.replace("_", " ")


def story_event_count(story: str) -> int:
    """K = the HMM-optimized number of events for the story.

    Read from the fitted HMM output story_events.pkl, whose first dimension is
    events_opt -- the K that maximized the Wasserstein optimization and that
    adjust_bpp_models passes to count-mode boundary extraction.
    """
    story_events, _ = pickle.load(
        open(os.path.join(TOPIC_MODEL_PATH, story, "story_events.pkl"), "rb")
    )
    return int(story_events.shape[0])


def bpp_event_index_by_sentence(story: str, n_sentences: int) -> list[int]:
    """0-based behavioral (BPP) event index for each sentence of the story.

    The boundary sentences are the second element of bpp_events.pkl, produced by
    model_optimization.adjust_bpp_models: the top-K button-press-proportion local
    maxima mapped to their containing sentences and deduplicated. These -- NOT
    the HMM event onsets -- are the boundaries the PCA was built from.

    A boundary sentence STARTS an event, which runs until the next boundary, so
    the K boundaries partition the narrative into K events. prep_story_recall_reg
    prepends sentence 0 (mode='begin'), so event j begins at the j-th boundary
    sentence and corresponds to row j of this narrative's block in
    Fig5D_Alt.csv.

    Returns a list of length n_sentences. Like hmm_event_index, this tiles every
    sentence: each belongs to exactly one event and each event is one contiguous
    run. Fig5D rows are recovered from the FIRST sentence of each event.
    """
    _, bounds = pickle.load(
        open(os.path.join(TOPIC_MODEL_PATH, story, "bpp_events.pkl"), "rb")
    )
    bounds = sorted(int(b) for b in np.insert(np.asarray(bounds), 0, 0))  # mode='begin'

    labels = [0] * n_sentences
    j = 0
    for s in range(n_sentences):
        # Advance to the event whose boundary this sentence has reached.
        while j + 1 < len(bounds) and s >= bounds[j + 1]:
            j += 1
        labels[s] = j
    return labels


def hmm_event_index_by_sentence(story: str, n_sentences: int) -> list[int]:
    """0-based HMM event index for each sentence of the story.

    event_times in story_events.pkl is a list of K (start, end) pairs in WINDOW
    space, because the topic model is fit on the sliding windows produced by
    topic_model.parse_window (STORY_WINDOW - 1 ramp-up windows, then one window
    per sentence). Subtracting WINDOW_OFFSET converts a window index to the
    sentence index it corresponds to; results are clipped into range because the
    earliest events fall entirely inside the ramp-up region.

    Events are written in order, so where two early events clip onto the same
    sentence the later one wins. Events lying entirely before sentence 0 cover
    no sentence and drop out; the surviving events are then renumbered from 0 so
    the column is 0-based and gap-free per narrative, like sentence_index.

    Returns a list of length n_sentences. The result is a proper partition:
    every sentence gets exactly one event, and each event is one contiguous run.
    """
    _, event_times = pickle.load(
        open(os.path.join(TOPIC_MODEL_PATH, story, "story_events.pkl"), "rb")
    )

    labels: list[int | None] = [None] * n_sentences
    for i, (start, end) in enumerate(event_times):
        s = max(0, int(start) - WINDOW_OFFSET)
        e = min(n_sentences - 1, int(end) - WINDOW_OFFSET)
        if e < 0:
            continue  # event lies entirely in the ramp-up region
        for x in range(s, e + 1):
            labels[x] = i

    assert all(v is not None for v in labels), f"unlabeled sentence in {story}"

    # Renumber the surviving event ids to a 0-based, gap-free sequence.
    remap = {e: j for j, e in enumerate(sorted(set(labels)))}  # type: ignore[arg-type]
    return [remap[v] for v in labels]  # type: ignore[index]


def _norm(tok: str) -> str:
    """Uppercase, keep only letters and apostrophes (drops punctuation/hyphens)."""
    return re.sub(r"[^A-Z']", "", tok.upper())


def sentence_indices(ref_words, transcript_text):
    """0-based sentence index for each reference word.

    Aligns the reference word list to the punctuated preprocessed transcript
    (they are the same tokens in the same order). The sentence counter
    increments after any transcript token ending in '.', '!' or '?'. When a
    reference word was split on a hyphen (two reference tokens for one
    transcript token), both pieces inherit that token's sentence index.
    """
    ttoks = []
    for t in transcript_text.split():
        ends = bool(re.search(r"[.!?][\"']*$", t))
        n = _norm(t)
        if n:
            ttoks.append((n, ends))

    ids = []
    ri = ti = 0
    sent = 0
    while ri < len(ref_words):
        rw = _norm(ref_words[ri])
        tw, ends = ttoks[ti] if ti < len(ttoks) else ("", True)
        if rw == tw:
            ids.append(sent)
            ri += 1
            ti += 1
            if ends:
                sent += 1
        elif ri + 1 < len(ref_words) and _norm(ref_words[ri]) + _norm(ref_words[ri + 1]) == tw:
            # one transcript token maps to two split reference tokens (e.g. hyphen)
            ids.append(sent)
            ids.append(sent)
            ri += 2
            ti += 1
            if ends:
                sent += 1
        else:
            # defensive fallback: keep in step, assign current sentence
            ids.append(sent)
            ri += 1
            ti += 1
            if ends:
                sent += 1

    assert len(ids) == len(ref_words)
    return ids


def build_story_frame(story: str) -> pd.DataFrame:
    # Prediction error measures
    with open(
        os.path.join(PRED_ERR_ALIGNED_RESULTS_PATH, MODEL_SIZE, f"{story}_{MODEL_SORT}.pickle"),
        "rb",
    ) as f:
        pred = pickle.load(f)

    sur = np.asarray(pred.Sur)
    ent = np.asarray(pred.Ent)[1:]   # align entropy to surprisal length
    kld = np.asarray(pred.KLD)       # Bayesian surprise
    N = len(sur)
    assert len(ent) == N and len(kld) == N, f"measure length mismatch in {story}"

    # Transient-increase variants, the form every downstream analysis uses (see
    # module docstring). Sets pred.Sur_tsi / Ent_tsi / KLD_tsi in place; Ent_tsi
    # takes the same [1:] slice as the raw entropy above.
    pred.calc_transient_increase(TSI_DRIFT)
    sur_tsi = np.asarray(pred.Sur_tsi)
    ent_tsi = np.asarray(pred.Ent_tsi)[1:]
    kld_tsi = np.asarray(pred.KLD_tsi)
    assert len(sur_tsi) == N and len(ent_tsi) == N and len(kld_tsi) == N, (
        f"tsi length mismatch in {story}"
    )

    # Reference token space = audio-timestamp word list (== BPP length)
    ts = pickle.load(open(os.path.join(TIMESTAMP_PATH, f"{story}_timestamp.pickle"), "rb"))
    ref_words = list(ts[0].wts["word"])  # gender 0 & 1 share the same word list
    # match[i] = the GPT-2 sub-tokens (punctuation included) that the prediction
    # pipeline merged into ref_words[i]; aligned 1:1 with the word list.
    ref_subtokens = list(ts[0].match)
    assert len(ref_subtokens) == len(ref_words), f"match/wordlist mismatch in {story}"

    bpp = np.loadtxt(os.path.join(BPP_DIR, f"{story}.txt"))
    assert len(bpp) == len(ref_words), f"BPP/wordlist mismatch in {story}"

    fix = len(ref_words) - N  # front offset of measures within reference space
    assert fix >= 0

    # Sentence membership per reference word, from the punctuated transcript.
    transcript_text = open(
        os.path.join(TRANSCRIPT_PATH, f"{story}-preprocessed.txt")
    ).read()
    sent_ids = sentence_indices(ref_words, transcript_text)

    # Event boundaries: the top-(K-1) BPP local maxima, where K is the
    # HMM-optimized number of events for the story. K events have K-1 internal
    # boundaries, matching the manuscript ("we then identified the corresponding
    # K-1 local maxima from the button-press proportion timeseries... We defined
    # these moments as the event boundaries"). Uses count-mode discrete NMS:
    # rank true BPP local maxima by height and keep the top K-1.
    K = story_event_count(story)
    peaks = extract_event_boundaries("count", story, EXP, K - 1, discrete=True)
    boundary_idx = set(int(p) for p in peaks)

    # HMM event index per sentence. Indexed by the absolute sentence id (before
    # the per-narrative re-basing below), so lookups use raw sent_ids[ref_i].
    n_sentences = max(sent_ids) + 1
    hmm_event_by_sent = hmm_event_index_by_sentence(story, n_sentences)

    # BPP boundary sentences -> row position in this story's Fig5D_Alt.csv block.
    bpp_event_by_sent = bpp_event_index_by_sentence(story, n_sentences)

    # Pause after each word in each recording; the two voices pause differently,
    # so a word is a pause word if either recording pauses >= LONG_PAUSE after it.
    pause_after = np.max(
        [pause_after_words(ts[g], os.path.join(ALIGNER_PATH, f"{v}_{story}_output.txt"))
         for g, v in enumerate(VOICES)],
        axis=0,
    )

    rows = []
    for k in range(N):
        ref_i = k + fix
        rows.append(
            {
                "word": ref_words[ref_i],
                "merged_subtokens": "".join(ref_subtokens[ref_i]),
                "subtokens": repr(list(ref_subtokens[ref_i])),
                "surprisal": sur_tsi[k],
                "entropy": ent_tsi[k],
                "bayesian_surprise": kld_tsi[k],
                "narrative": story_label(story),
                "button_press_prop": bpp[ref_i],
                "event_boundary": 1 if ref_i in boundary_idx else 0,
                # Re-base so the first token of each narrative starts at sentence 0.
                "sentence_index": sent_ids[ref_i] - sent_ids[fix],
                "hmm_event_index": hmm_event_by_sent[sent_ids[ref_i]],
                "bpp_event_index": bpp_event_by_sent[sent_ids[ref_i]],
                "pause_word": int(pause_after[ref_i] >= LONG_PAUSE),
            }
        )
    df = pd.DataFrame(rows)
    check_alignment(df, story)
    return df[COLS]


def check_alignment(df: pd.DataFrame, story: str) -> None:
    """Assert hmm_event_index lines up cleanly with sentence_index.

    Guards the invariants the table is meant to carry:
      - hmm_event_index is constant within a sentence (events never split one)
      - each event is one contiguous run of sentences (never reappears later)
      - event ids are 0-based and gap-free
    """
    per_sent = df.groupby("sentence_index").agg(
        n_event=("hmm_event_index", "nunique"),
        event=("hmm_event_index", "first"),
    )

    assert (per_sent.n_event == 1).all(), f"event index splits a sentence in {story}"

    events = per_sent.event.tolist()
    runs = [e for i, e in enumerate(events) if i == 0 or e != events[i - 1]]
    assert len(runs) == len(set(runs)), f"non-contiguous HMM event in {story}"
    assert sorted(set(events)) == list(range(len(set(events)))), (
        f"event ids not 0-based and gap-free in {story}"
    )


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for story in ALL_STORIES:
        df = build_story_frame(story)
        df.to_csv(os.path.join(OUT_DIR, f"{story}.csv"), index=False)
        # Report K alongside the number of distinct boundary sentences: the two
        # differ when early events clip onto sentence 0 (see module docstring).
        K = story_event_count(story)
        n_events = int(df.hmm_event_index.max()) + 1
        print(
            f"{story}: {df.shape[0]} tokens x {df.shape[1]} columns, "
            f"{int(df.event_boundary.sum())} boundaries, "
            f"{int(df.sentence_index.max()) + 1} sentences, "
            f"HMM K={K} -> {n_events} events, "
            f"alignment OK"
        )


if __name__ == "__main__":
    main()
