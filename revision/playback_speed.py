"""
Playback speed check for the reviewer's Stimulus Material question
("how many tokens per second on average?").

Run from the repo root:
    python revision/playback_speed.py

Reports words/second per narrative for each narrator (male/female), plus a
male-vs-female paired test. Rate = (number of forced-aligned words) /
(last offset - first onset). Note these are spoken WORDS (the aligner's units),
the same axis the button presses and prediction measures live on -- not GPT-2
subword tokens.
"""

import os
import sys
import glob
import pickle

import numpy as np
from scipy import stats

sys.path.append(".")
from Constants import TIMESTAMP_PATH  # noqa: E402


def playback_speed():
    print("=== Playback speed (words/second) ===")
    print(f"{'Narrative':24s} {'Male':>6s} {'Female':>7s}")

    male, female = [], []
    for p in sorted(glob.glob(os.path.join(TIMESTAMP_PATH, "*_timestamp.pickle"))):
        story = os.path.basename(p).replace("_timestamp.pickle", "")
        ts_list = pickle.load(open(p, "rb"))  # [male_ts, female_ts]
        rates = []
        for ts in ts_list:
            dur = ts.wts["offset"][-1] - ts.wts["onset"][0]
            rates.append(ts.count / dur)
        male.append(rates[0])
        female.append(rates[1])
        print(f"{story:24s} {rates[0]:6.2f} {rates[1]:7.2f}")

    male, female = np.array(male), np.array(female)
    t, pv = stats.ttest_rel(female, male)
    print()
    print(f"Male   voice: mean {male.mean():.2f} words/s (range {male.min():.2f}-{male.max():.2f})")
    print(f"Female voice: mean {female.mean():.2f} words/s (range {female.min():.2f}-{female.max():.2f})")
    print(f"Overall mean: {np.concatenate([male, female]).mean():.2f} words/s")
    print(f"Female - Male: {np.mean(female - male):+.3f} words/s, paired t({len(male)-1})={t:.2f}, p={pv:.3f}")


if __name__ == "__main__":
    playback_speed()
