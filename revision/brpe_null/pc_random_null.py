"""Online BRPE (Fig 2) of the three principal components, against the story-level random (circular-shift) null.

Every word is scored on the PCs from build_fig5d.py, the same way its multiscale "word"
sheet is: the TSI measures are z-scored with the mean and SD of the boundary sentences the
PCA was fit on (Fig5D_Alt.csv) and projected onto the sign-anchored components in
Fig5D_Alt_PC_loadings.csv. BRPE and the null are then
computed exactly as in random_null.py, with the PC scores in place of the measures. In
each null draw the raw measures of each story are rotated by one random offset, TSI is
recomputed and the rotated measures are projected with the same mean, SD and components.

Output: plots/brpe_pc_random_null.png (+ .pdf), brpe_pc_random_null_results.csv
"""
import concurrent.futures as cf
import os

import numpy as np
import pandas as pd
from scipy import stats

# common puts the GPredicT root on sys.path, so it is imported before the project modules
from common import HERE, MAX_WORKERS, N_PERM, PRED_PATH, W, maxstat_pvalue, plot, presses, results_path, save_results
from ButtonPress.BRPE.BRPE_analysis_online import _BRPENullOnline
from Constants import ALL_STORIES, MODEL_SORT, ONLINE_NUM_SUB, TSI_DRIFT

NAME = "brpe_pc_random_null"
FIG5D_PATH = os.path.join(HERE, "..", "Fig5D_Alt.csv")
LOADINGS_PATH = os.path.join(HERE, "..", "Fig5D_Alt_PC_loadings.csv")
MEASURES = ["Surprisal", "Entropy", "Bayesian Surprise"]  # Fig5D / loadings names, in loadings row order
PCS = ["PC1", "PC2", "PC3"]


def projection() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean and SD of the boundary-sentence measures the PCA was fit on, and the components (rows = PCs)."""
    fit_rows = pd.read_csv(FIG5D_PATH)[MEASURES].to_numpy()
    loadings = pd.read_csv(LOADINGS_PATH, index_col=0)
    assert list(loadings.index[:3]) == MEASURES
    components = loadings.iloc[:3].to_numpy().T
    return fit_rows.mean(0), fit_rows.std(0, ddof=1), components


class _BRPEPCNull(_BRPENullOnline):
    """_BRPENullOnline with each story's (rolled) TSI measures replaced by their PC scores."""
    def __init__(self, *args, mean, sd, components, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.mean, self.sd, self.components = mean, sd, components

    def _measures(self, raw, roll):
        Z = (np.column_stack(super()._measures(raw, roll)) - self.mean) / self.sd
        return list((Z @ self.components.T).T)


def main():
    if not os.path.exists(results_path(NAME)):
        mean, sd, components = projection()
        helper = _BRPEPCNull(ALL_STORIES, presses(), PRED_PATH, MODEL_SORT, W, TSI_DRIFT, ONLINE_NUM_SUB,
                             mean=mean, sd=sd, components=components)
        rows = helper.rows()
        chunks = [("roll", c, len(a)) for c, a in enumerate(np.array_split(np.arange(N_PERM), MAX_WORKERS * 4))]
        with cf.ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
            null = np.concatenate(list(executor.map(helper, chunks)))
        observed, sem = rows.mean(axis=0), stats.sem(rows, axis=0)
        save_results(observed, sem, null, maxstat_pvalue(observed, null), NAME, labels=PCS)
    plot(NAME, "Random null", labels=PCS)


if __name__ == "__main__":
    main()
