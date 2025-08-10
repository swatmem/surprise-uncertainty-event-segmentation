import os, sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt # type: ignore
import re
import seaborn as sns # type: ignore

sys.path.append('.')
from Constants import ONLINE_CROSS_VAL_PATH

def load_reg_results(path: str, null: bool = False) -> pd.DataFrame:
    """
    Load the results of cross validation and calculating the mean correlation for each prediction error measure.

    Args:
        path (str): The path to the results.
        null (bool, optional): Whether targeting null test result.

    Return:
        pd.DataFrame: Regression results table.
    """
    sum_df = pd.DataFrame()
    for file in os.listdir(path):
        check = re.match(rf'pred_correlation_(\d+){"_null" if null else ""}.csv', file)
        if check is not None:
            window_size = int(re.findall(r'(\d+)', file)[0])
            df = pd.read_csv(os.path.join(path, file))
            header_T = {0: 'Surprisal', 1: 'Entropy', 2: 'KLD', 3: 'CE'}
            sum_df = pd.concat([sum_df, df['mean'].to_frame(name=window_size).T.rename(columns=header_T)], axis=0)
    sum_df = sum_df.sort_index().T
    return sum_df

if __name__ == "__main__":
    result_path = ONLINE_CROSS_VAL_PATH
    null = False

    df = load_reg_results(result_path, null=null)
    sns.heatmap(df, annot=True, cmap='Reds', cbar_kws={'label': 'Correlation'})
    plt.xlabel('Window Size')
    plt.ylabel('Pred Error Measures')
    plt.title('Correlation between Pred Measures and Button Press')
    plt.savefig(os.path.join(result_path, f'pred_correlation_heatmap{"_null" if null else ""}.pdf'))
    plt.show()