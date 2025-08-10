import os, sys
import re
import numpy as np
import pandas as pd

sys.path.append(".")

def process_reg_result(result_path: str):
    corr_name = r'pred_correlation_(\d+).csv'
    null_test_name = 'null_test.csv'

    all_df = pd.DataFrame()

    for file in os.listdir(result_path):
        if re.match(corr_name, file):
            window_size = int(re.match(corr_name, file).group(1))
            df = pd.read_csv(os.path.join(result_path, file), index_col=0)
            all_df[window_size] = df['mean']
        elif file == null_test_name:
            null_test = pd.read_csv(os.path.join(result_path, file), index_col=0)
    
    all_df.sort_index(axis=1, inplace=True)
    return all_df, null_test

def combine_reg_results(result_path: str):
    all_df, null_test = process_reg_result(result_path)
    all_df = all_df.T
    null_test = null_test
    new_df = pd.DataFrame({col: [(a, b) for a, b in zip(all_df[col], null_test[col])] for col in all_df.columns})

    return new_df

if __name__ == '__main__':
    path = 'Regression/cross_val_vgroup_results'
    all_df, null_test = process_reg_result(path)
    print(all_df.T)
    print(null_test.T)

    a = combine_reg_results(path)
    print(a)
    a.to_csv(os.path.join(path, 'combined_results.csv'))
