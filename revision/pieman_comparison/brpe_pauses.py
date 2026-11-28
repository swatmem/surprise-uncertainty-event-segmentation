"""BRPE of each story with presses made during long pauses excluded, and with only those presses.

Pauses come from ButtonPress/BP_Word_align/pauses.pause_intervals (aligner silences plus
word time beyond 0.8 s, merged, kept if >= 1 s), from the recording each participant heard.

Output (plots/, as .png and .pdf): fig_brpe_pauses_excl1s, fig_brpe_pauses_only1s
"""
import numpy as np

from ButtonPress.BP_Word_align.pauses import LONG_PAUSE, in_pause, pause_intervals
from common import ALL_STORIES, collect, group, label, plot_grid

CONDS = [
    ("Pauses >= 1 s excluded", False, "fig_brpe_pauses_excl1s"),
    ("Only presses within pauses >= 1 s", True, "fig_brpe_pauses_only1s"),
]


def press_words(t, ts, n_words):
    """Same words as find_word_of_BP: the Word_TS window [onset_i, onset_i+1) containing each press."""
    on = np.asarray(ts.wts["onset"])
    return np.unique(np.searchsorted(on, t, side="right") - 1) - (ts.count - n_words)


def main():
    data = collect()
    stories = list(ALL_STORIES) + ["Pieman"]
    pauses = {s: [pause_intervals(p, LONG_PAUSE) for p in data[s]["aligners"]] for s in stories}
    for title, inside, name in CONDS:
        panels = []
        for s in stories:
            d = data[s]
            idx, n, tot = [], 0, 0
            for sub in d["subs"]:
                m = in_pause(sub["times"], pauses[s][sub["gender"]])
                m = m if inside else ~m
                idx.append(press_words(sub["times"][m], d["ts"][sub["gender"]], d["n_words"]))
                n, tot = n + m.sum(), tot + len(m)
            panels.append((f"{s}\n({n} presses, {n / tot * 100:.0f}% kept)", group(idx, d["meas"])))
        plot_grid(panels, f"BRPE, {title} (mean ± SEM)", name)


if __name__ == "__main__":
    main()
