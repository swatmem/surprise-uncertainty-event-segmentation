import os, sys
import numpy as np
import pandas as pd
import pickle
from typing import Callable
from scipy import stats  # type: ignore

sys.path.append(".")
from ButtonPress.BP_Word_align.button_press import retrieve_raw_BPP_online
from Regression.linear_regression import construct, reg_fit
from Regression.cross_validation import _feat_label_split, _prep_pred_errors, calc_significance
from Constants import ALL_STORIES, PRED_ERR_RESULTS_PATH, MODEL_SORT, MODEL_SIZE, PEMs, ONLINE_CROSS_VAL_GROUP_PATH

def align_story_length(pred_errors: np.ndarray, story_length: int) -> np.ndarray:
    if pred_errors.shape[0] > story_length:
        return pred_errors[:story_length]
    else:
        dif = story_length - pred_errors.shape[0]
        return np.concatenate((pred_errors, pred_errors[:dif]), axis=0)

def divide_bpp_groups(BPP: np.ndarray, group_size: int = 25) -> np.ndarray:
    """
    Divides the given BPP array into groups of a specified size and calculates the mean for each group.

    Args:
        BPP (np.ndarray): The input array to be divided into groups.
        group_size (int, optional): The size of each group. Defaults to 25.

    Returns:
        np.ndarray: An matrix containing the mean values for each group.
    """
    groups = np.zeros((BPP.shape[0] // group_size, BPP.shape[1]))
    for i in range(0, BPP.shape[0], group_size):
        groups[i // group_size] = np.mean(BPP[i : i + group_size], axis=0)
    return groups


def prep_data(BPP_mat_list: list[tuple[str, np.ndarray]]) -> list[tuple[str, np.ndarray]]:
    output = []
    for story, BPP_mat in BPP_mat_list:
        for i in range(BPP_mat.shape[0]):
            output.append((story, BPP_mat[i]))

    return output


def cross_val_group(
    test_story: str,
    BPP_by_story: list[tuple[str, np.ndarray]],
    pred_index: int,
    drift: float = 0.03,
    window_size: int = 20,
    display: bool = False,
    alpha: float = 0.001,
    reg_type: str = "Lasso",
    null_test: Callable[str,str] | None = None, # type: ignore
) -> tuple[np.ndarray, np.ndarray]:
    """
    Perform cross-validation for regression by group.

    Args:
        test_story (str): The name of the test story.
        BPP_by_story (list[tuple[str, np.ndarray]]): A list of tuples containing the story name and its corresponding BPP data.
        pred_index (int): The index of the prediction.
        drift (float, optional): The drift value. Defaults to 0.03.
        window_size (int, optional): The window size. Defaults to 20.
        display (bool, optional): Whether to display the results. Defaults to False.
        alpha (float, optional): The alpha value for regularization. Defaults to 0.001.
        reg_type (str, optional): The type of regression. Defaults to "Lasso".

    Returns:
        tuple[np.ndarray, np.ndarray]: A tuple containing the R2 scores and correlations.
    """
    sort = MODEL_SORT
    pred_path = lambda story_name: os.path.join(PRED_ERR_RESULTS_PATH, MODEL_SIZE, f"{story_name}_{sort}.pickle")
    clf = None

    _x_train, _y_train = [], []
    test_case = []
    for story, bpp in BPP_by_story:
        if null_test: story = null_test(story)
        with open(pred_path(story), "rb") as f:
            pred_errors = pickle.load(f)
        
        pred_data = _prep_pred_errors(pred_errors, pred_index, drift)

        if null_test: pred_data = align_story_length(pred_data, bpp.shape[0])

        _x, _y = _feat_label_split(pred_data, bpp, window_size, drift)
        if story == test_story:
            test_case.append((_x, _y))
        else:
            _x_train.append(_x)
            _y_train.append(_y)

    x_train = np.concatenate(_x_train, axis=0)
    y_train = np.concatenate(_y_train, axis=0)

    # x_train = x_train.reshape(x_train.shape[0], -1)
    # x_test = x_test.reshape(x_test.shape[0], -1)

    clf = reg_fit(x_train, y_train, alpha, clf, type=reg_type)

    all_R2 = np.zeros(len(test_case))
    all_corr = np.zeros(len(test_case))
    for idx, (x_test, y_test) in enumerate(test_case):
        R2 = clf.score(x_test, y_test)
        corr = np.corrcoef(clf.predict(x_test), y_test)[0, 1]
        if display:
            print(f"Cross validation\n     R2 Score: {R2}\n  Correlation: {corr}")
        all_R2[idx] = R2
        all_corr[idx] = corr

    return all_R2, all_corr


def calc_all_corr_by_group():
    """
    Calculate correlations by group for each window size and prediction index.
    """
    all_stories = ALL_STORIES
    # PEMs = ['Entropy']
    window_size_group = [1,15,20,50,100,150,200]
    group_size = 200
    drift = 0.03
    alpha = 0.001
    reg_type = "Lasso"
    save_path = ONLINE_CROSS_VAL_GROUP_PATH

    if not os.path.exists(save_path): os.makedirs(save_path)

    # BPP = retrieve_raw_BPP()

    # pickle.dump(BPP, open("Regression/BPP_raw.pickle", "wb"))

    with open("Regression/BPP_raw.pickle", "rb") as f:
        BPP = pickle.load(f)

    BPP = prep_data(map(lambda s: (s[0], divide_bpp_groups(s[1], group_size)), BPP))

    for window_size in window_size_group:
        result = pd.DataFrame(columns=all_stories,index=PEMs)
        for pred_index in range(len(PEMs)):
            print(f'{PEMs[pred_index]:-^30}')
            for story in all_stories:
                R2,corr = cross_val_group(
                    story,
                    BPP,
                    pred_index,
                    drift=drift,
                    window_size=window_size,
                    alpha=alpha,
                    reg_type=reg_type,
                    display=True
                    )
                result.loc[PEMs[pred_index],story] = np.mean(corr)
        for PEM in PEMs:
            result.at[PEM,'mean'] = np.mean(result.loc[PEM,:])
            
        result.to_csv(os.path.join(save_path,f'pred_correlation_{window_size}.csv'))

def remove_nan(arr: np.ndarray) -> np.ndarray:
    """
    Remove NaN values from a NumPy array.

    Args:
        arr (np.ndarray): Input array from which NaN values need to be removed.

    Returns:
        np.ndarray: Array with NaN values removed.
    """
    return arr[~np.isnan(arr)]

def fisher_transform(r: np.ndarray) -> np.ndarray:
    """
    Applies the Fisher transformation to an array of correlation coefficients.

    The Fisher transformation is used to stabilize the variance of correlation
    coefficients and make their distribution more normal. It is defined as:

        z = 0.5 * ln((1 + r) / (1 - r))

    where `r` is the correlation coefficient.

    Args:
        r (np.ndarray): An array of correlation coefficients.

    Returns:
        np.ndarray: An array of transformed values.
    """
    return 0.5 * np.log((1 + r) / (1 - r))

def null_test_by_group():
    all_stories = ALL_STORIES
    pred_indices = [0,1,2]
    # pred_indices = [1]
    window_size_group = [1,15,20,50,100,150,200]
    # window_size_group = [1]
    group_size = 200
    drift = 0.03
    alpha = 0.001
    reg_type = "Lasso"
    save_path = ONLINE_CROSS_VAL_GROUP_PATH

    # BPP = retrieve_raw_BPP()

    # pickle.dump(BPP, open("Regression/BPP_raw.pickle", "wb"))

    with open("Regression/BPP_raw.pickle", "rb") as f:
        BPP = pickle.load(f)

    BPP = prep_data(map(lambda s: (s[0], divide_bpp_groups(s[1], group_size)), BPP))

    num_groups_per_story = len(BPP) // len(all_stories)

    all_corr = np.empty((len(window_size_group), len(all_stories), len(pred_indices), len(all_stories)))
    for id1, window_size in enumerate(window_size_group):
        for null_dist in range(len(all_stories)):
            def null_func(story):
                ind = all_stories.index(story)
                if ind + null_dist >= len(all_stories):
                    return all_stories[ind+null_dist-len(all_stories)]
                return all_stories[ind+null_dist]
        
            for id2, pred_index in enumerate(pred_indices):
                print(f'{PEMs[pred_index]:-^30}')
                null_corr = []
                for id3, story in enumerate(all_stories):
                    R2,corr = cross_val_group(
                        story,
                        BPP,
                        pred_index,
                        drift=drift,
                        window_size=window_size,
                        alpha=alpha,
                        reg_type=reg_type,
                        display=True,
                        null_test=null_func
                        )
                    all_corr[id1, null_dist, id2, id3] = np.mean(corr)
    
    result = pd.DataFrame(columns=window_size_group,index=PEMs)
    for window_size in range(all_corr.shape[0]):
        for id, pred_index in enumerate(pred_indices):
            null_corr = all_corr[window_size,1:,id,:].reshape(-1)
            real_corr = all_corr[window_size,0,id,:].reshape(-1)
            null_corr = remove_nan(null_corr)
            real_corr = remove_nan(real_corr)
            result.loc[PEMs[pred_index],window_size_group[window_size]] = stats.ttest_ind(real_corr, null_corr, equal_var=False, alternative="greater").pvalue
            print(f'{PEMs[pred_index]} P-Value: {stats.ttest_ind(real_corr, null_corr, equal_var=False, alternative="greater").pvalue}')
    
    if len(window_size_group) == 7:
        result.T.to_csv(os.path.join(save_path,'null_test.csv'))

                



if __name__ == "__main__":
    calc_all_corr_by_group()
    null_test_by_group()