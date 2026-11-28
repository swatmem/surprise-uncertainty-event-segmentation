"""Online BRPE (Fig 2) against a sentence-final matched null.

Each draw moves every press to a random word of the same story with the same
sentence-final status (last word of a sentence in token_measures/ or not), keeping each
participant's press count. The null mean is the BRPE profile expected from sentence
position alone. Positions are standardized by the null mean and SD before the max
statistic, since this null is not centered on zero.

Replacement words are drawn independently for each participant, so this null leaves out
story-level variability and is narrower than the random null; read small differences
away from the boundary with that in mind.

Output: plots/brpe_sentence_null.png (+ .pdf), brpe_sentence_null_results.csv
"""
import os

from common import maxstat_pvalue, plot, results_path, run_null, save_results, sentence_final


def main():
    if not os.path.exists(results_path("brpe_sentence_null")):
        observed, sem, null = run_null("sentence", sentence_final=sentence_final())
        p_max = maxstat_pvalue(observed, null, standardize=True)
        save_results(observed, sem, null, p_max, "brpe_sentence_null")
    plot("brpe_sentence_null", "Sentence null", null_mean=True)


if __name__ == "__main__":
    main()
