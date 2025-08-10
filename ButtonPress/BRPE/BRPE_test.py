import os, sys
import numpy as np
import matplotlib.pyplot as plt
import pickle
from scipy.stats import ttest_ind, ttest_rel # type: ignore
from statsmodels.stats.multitest import fdrcorrection # type: ignore

sys.path.append('.')
from Constants import ONLINE_BRPE_RESULTS_PATH, PEMs

def BRPE_test(sub_results_pem1: np.ndarray, sub_results_pem2: np.ndarray) -> list:
    assert sub_results_pem1.shape == sub_results_pem2.shape, "Input arrays must have the same shape"

    test_results = []
    for ind in range(sub_results_pem1.shape[1]):
        test_results.append(
            ttest_rel(sub_results_pem1[:, ind], sub_results_pem2[:, ind], alternative='two-sided')
        )

    return test_results


def test_online_BRPE():
    data_path = ONLINE_BRPE_RESULTS_PATH
    
    all_BRPE = pickle.load(open(os.path.join(data_path, "all_BRPE.pkl"), "rb"))
    avg_BRPE = np.loadtxt(os.path.join(data_path, "average_BRPE.txt"))

    for ii, pem1 in enumerate(PEMs):
        for jj, pem2 in enumerate(PEMs):
            if ii >= jj:
                continue
            
            sub_results_pem1 = all_BRPE[:, ii, :]
            sub_results_pem2 = all_BRPE[:, jj, :]
            
            test_results = BRPE_test(sub_results_pem1, sub_results_pem2)
            
            # Extract p-values from test results
            p_values = np.array([result.pvalue for result in test_results])
            t_stats = np.array([result.statistic for result in test_results])
            
            rejected, corrected_p_values = fdrcorrection(p_values, alpha=0.05, method='indep', is_sorted=False)

            # Create x-axis values (time windows)
            x_values = np.arange(len(p_values))
            
            plt.figure()
            plt.plot(x_values, avg_BRPE[ii, :], label=f'{pem1}', color='blue')
            plt.plot(x_values, avg_BRPE[jj, :], label=f'{pem2}', color='orange')
            plt.title(f'{pem1} vs {pem2}')
            plt.xlabel('Time Window')
            plt.ylim(-0.03, 0.09)
            plt.legend(loc='upper right')
            
            # Fill areas with significant differences (p < 0.05)
            plt.fill_between(x_values, -1, 1, where=(corrected_p_values < 0.001) & (t_stats > 0), color='lightblue', alpha=0.5) # type: ignore
            plt.fill_between(x_values, -1, 1, where=(corrected_p_values < 0.001) & (t_stats < 0), color='moccasin', alpha=0.5) # type: ignore

            plt.savefig(os.path.join(data_path, f'BRPE_diff_{pem1}_{pem2}.pdf'))


if __name__ == "__main__":
    test_online_BRPE()
    plt.show()
    