"""Online BRPE (Fig 2) against a story-level random (circular-shift) null.

Each draw rotates every story's raw measures by one random offset, shared by all
participants who heard that story, and recomputes TSI and BRPE with the real presses.
Significance is the max statistic across all 101 positions, per measure.

Output: plots/brpe_random_null.png (+ .pdf), brpe_random_null_results.csv
"""
import os

from common import maxstat_pvalue, plot, results_path, run_null, save_results


def main():
    if not os.path.exists(results_path("brpe_random_null")):
        observed, sem, null = run_null("roll")
        p_max = maxstat_pvalue(observed, null)
        save_results(observed, sem, null, p_max, "brpe_random_null")
    plot("brpe_random_null", "Random null")


if __name__ == "__main__":
    main()
