import os, sys
import pandas as pd
import numpy as np
from scipy import stats # type: ignore

sys.path.append('')
from ButtonPress.graphing import get_name_func,get_order
from check_similarity import check_participant_similarity

def calc_current_similarity(sub_num: int, bin_path: str, bpp_path: str, _null: bool = False):
    """
    Calculate the current similarity value for a in-person participant.

    Args:
        sub_num (int): The participant number.
        bin_path (str): The path to the binary sequence file.
        bpp_path (str): The path to the bpp file.
        _null (bool, optional): Flag indicating whether to calculate similarity with null data. Defaults to False.

    Returns:
        np.ndarray: An array of similarity values.
    """
    with open(os.path.join(bin_path,f'sub-{sub_num:03}_binseq.txt'),'r') as f:
        sub_data = []
        for i in range(4):
            sub_data.append(np.fromstring(f.readline(),dtype=int,sep=','))
    
    order = get_order()[sub_num]

    get_name = get_name_func()
    
    similarity = np.empty(5)
    for i in range(5): similarity[i] = np.nan
    for i in range(4):
        story_name = get_name(order[i])
        if _null:
            null_list = np.zeros(sub_data[i].size)
            for j in np.random.randint(0,sub_data[i].size, 25): null_list[j] = 1
            similarity[order[i]]= check_participant_similarity(null_list, story_name, bpp_path)
        else:
            similarity[order[i]]= check_participant_similarity(sub_data[i], story_name, bpp_path)

    return similarity

def is_outlier(population: np.ndarray, value: float, threshold: float = 2.5) -> bool:
    """
    Checks if a given value is an outlier in a population.

    Args:
        population (np.ndarray): The population of values to compare against.
        value (float): The value to check if it is an outlier.
        threshold (float, optional): The number of standard deviations away from the mean to consider a value as an outlier. Defaults to 2.5.

    Returns:
        bool: True if the value is an outlier, False otherwise.
    """
    mean = np.nanmean(population)
    std = np.nanstd(population)
    return abs(value-mean) > threshold * std

if __name__ == '__main__':
    bin_path = 'Classification/data/binary_seq'
    bpp_path = 'ButtonPress/plots/ButtonPressProportion'

    sub_start = 1
    sub_end = 35
    exclude = [3]

    similarity_result = np.zeros((sub_end-sub_start-len(exclude)+1,5))
    index = 0
    for sub_num in range(sub_start,sub_end+1):
        if sub_num in exclude: continue
        similarity_result[index]= calc_current_similarity(sub_num, bin_path, bpp_path)
        index += 1

    similarity_result_null = np.zeros((sub_end-sub_start-len(exclude)+1,5))
    index = 0
    for sub_num in range(sub_start,sub_end+1):
        if sub_num in exclude: continue
        similarity_result_null[index]= calc_current_similarity(sub_num, bin_path, bpp_path, _null=True)
        index += 1

    print(similarity_result)
    print(np.nanmean(similarity_result, axis=0))
    print( np.nanstd(similarity_result, axis=0))
    print(similarity_result_null)
    print(np.nanmean(similarity_result_null, axis=0))
    print( np.nanstd(similarity_result_null, axis=0))
    for i in range(5):
        print(stats.ttest_ind(similarity_result[:,i], similarity_result_null[:,i], equal_var=False, nan_policy='omit'))
    
    for i in range(5):
        count = 0
        for value in similarity_result_null[:,i]:
            if not np.isnan(value):
                if is_outlier(similarity_result[:,i], value):
                    print(value)
                    count += 1
                # t_stat, p_value = stats.ttest_1samp(similarity_result[:,i], value, nan_policy='omit')
                # if p_value > 0.0001:
                #     print(value)
                #     count += 1
        print(count)
        print()