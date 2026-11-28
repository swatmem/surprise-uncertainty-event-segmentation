"""In-person BRPE (Fig 4) against a story-level random (circular-shift) null.

Each draw rotates every story's raw measures by one random offset, shared by all
subjects who heard that story, and recomputes TSI and each subject's BRPE (averaged
over their 4 stories) with the real presses. Significance is the max statistic across
all 101 positions, per measure.

Output: plots/brpe_inperson_random_null.png (+ .pdf), brpe_inperson_random_null_results.csv
"""
import os

from common import maxstat_pvalue, plot, results_path, run_inperson_null, save_results


def main():
    if not os.path.exists(results_path("brpe_inperson_random_null")):
        observed, sem, null = run_inperson_null()
        p_max = maxstat_pvalue(observed, null)
        save_results(observed, sem, null, p_max, "brpe_inperson_random_null")
    plot("brpe_inperson_random_null", "Random null", ylim=(-0.04, 0.12))


if __name__ == "__main__":
    main()
