"""
Pause detection from the forced-aligner output.

A pause is non-speech time inside the speech span: the P2FA "sp" (silence) rows,
plus the part of any word beyond WORD_CAP seconds, because P2FA sometimes
stretches a word over a silence instead of emitting an "sp" row (common in live
recordings such as Pieman). Adjacent pieces are merged first, then a pause is
kept if the merged interval lasts at least min_dur seconds.

Word_TS (aligned_preprocessing) absorbs every silence into the preceding word's
window, so a press made during a pause is credited to the word before it. Each
pause is therefore assigned to the word whose Word_TS window contains its start.

The aligner output is "<WORD>, <onset>, <offset>, " per line, in seconds
(ButtonPress/output/{Male,Female}_<story>_output.txt).
"""
import numpy as np

WORD_CAP = 0.8      # word time beyond this (s) counts as pause
MIN_PAUSE = 0.3     # shortest silence (s) reported as a pause
LONG_PAUSE = 1.0    # pause length (s) that marks a pause word


def read_aligner(path: str) -> list[tuple[str, float, float]]:
    """(word, onset, offset) rows of a P2FA output file, "sp" rows included."""
    rows = [line.split(", ") for line in open(path)]
    return [(r[0], float(r[1]), float(r[2])) for r in rows if len(r) >= 3]


def pause_intervals(path: str, min_dur: float = MIN_PAUSE, word_cap: float = WORD_CAP) -> list[tuple[float, float]]:
    """Merged non-speech intervals (start, end) of at least min_dur seconds."""
    al = read_aligner(path)
    ivs = [(a, b) for w, a, b in al if w == "sp"]
    ivs += [(a + word_cap, b) for w, a, b in al if w != "sp" and b - a > word_cap]
    ivs.sort()
    merged: list[list[float]] = []
    for a, b in ivs:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged if b - a >= min_dur]


def pause_after_words(timestamp, path: str, min_dur: float = MIN_PAUSE, word_cap: float = WORD_CAP) -> np.ndarray:
    """Length (s) of the pause following each word of a Word_TS, 0 where there is none.

    A pause belongs to the word whose window [onset_i, onset_{i+1}) contains the
    pause's start, i.e. the word a press made during that pause is credited to.
    """
    onset = np.asarray(timestamp.wts["onset"])
    out = np.zeros(len(onset))
    for a, b in pause_intervals(path, min_dur, word_cap):
        i = int(np.searchsorted(onset, a, side="right")) - 1
        if 0 <= i < len(out):
            out[i] = max(out[i], b - a)
    return out


def in_pause(times: np.ndarray, intervals: list[tuple[float, float]]) -> np.ndarray:
    """Boolean mask of the times (s) that fall inside any interval."""
    mask = np.zeros(len(times), bool)
    for a, b in intervals:
        mask |= (times >= a) & (times < b)
    return mask
