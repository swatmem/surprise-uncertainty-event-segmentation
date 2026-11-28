"""BRPE from the first 955 words of each GPredicT story with its own presses, Pieman (955 words) for reference.

Measures are cut to the first 955 words (story mean taken over that span) and only
presses on those words are kept.

Output (plots/, as .png and .pdf): pieman_first955_own_presses
"""
import numpy as np

from common import ALL_STORIES, CHUNK, W, collect, group, label, mean_sem, plot_grid


def main():
    data = collect()
    panels = []
    for story in ALL_STORIES:
        d = data[story]
        idx = [s["idx"] for s in d["subs"]]
        rows = group(idx, d["meas"], 0, CHUNK)
        panels.append((f"{label(story)}\nfirst {CHUNK} of {d['n_words']} words, N={len(rows)}", rows))
        full = group(idx, d["meas"])
        n_kept = np.array([(i < CHUNK).sum() for i in idx])
        r = [np.corrcoef(rows.mean(0)[j], full.mean(0)[j])[0, 1] for j in range(3)]
        print(f"{story:22s} presses in first {CHUNK} words: median {np.median(n_kept):.0f}, {(n_kept == 0).sum()} with none; "
              f"r(first {CHUNK}, full) = {np.round(r, 2)}; at press {np.round(rows.mean(0)[:, W], 3)} vs full {np.round(full.mean(0)[:, W], 3)}; "
              f"mean SEM {np.round(mean_sem(rows)[1].mean(1), 3)}")
    pm = group([s["idx"] for s in data["Pieman"]["subs"]], data["Pieman"]["meas"])
    print(f"{'Pieman':22s} mean SEM {np.round(mean_sem(pm)[1].mean(1), 3)}")
    panels.append((f"Pieman\nfull story ({CHUNK} words), N={len(pm)}", pm))
    plot_grid(panels, f"BRPE from the first {CHUNK} words of each GPredicT story with its own presses (mean ± SEM), Pieman for reference",
              "pieman_first955_own_presses")


if __name__ == "__main__":
    main()
