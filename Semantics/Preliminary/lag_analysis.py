import os, sys
import numpy as np
import pickle
import matplotlib.pyplot as plt
from scipy import stats # type: ignore

sys.path.append('.')
from Semantics.topic_model.subject_event_recall import get_all_sub_events
from Semantics.memory_regression.topic_regression import extract_boundary_pem, load_pred_errors
from Constants import ALL_STORIES, PEMs, TOPIC_MODEL_PATH, PRELIMINARY_RESULTS_PATH, ONLINE_EXP_VERSIONS

def calc_recall_lags(sub_events: np.ndarray, lag_range: int = 5) -> np.ndarray:
    """
    Calculate the distribution of recall lags for a sequence of events.

    Args:
        sub_events (np.ndarray): An array of event indices.
        lag_range (int): The range of lags to consider. Default is 5.

    Returns:
    np.ndarray: A normalized array representing the distribution of recall lags.
                The array has a length of 2*lag_range + 3, where:
                - The first element counts lags less than -lag_range.
                - The last element counts lags greater than lag_range.
                - The middle elements count lags within the range [-lag_range, lag_range].
    """
    lags = np.zeros(2*lag_range + 3)
    for i in range(1, len(sub_events)):
        if sub_events[i] - sub_events[i-1] < -lag_range:
            lags[0] += 1
        elif sub_events[i] - sub_events[i-1] > lag_range:
            lags[-1] += 1
        else:
            lags[sub_events[i] - sub_events[i-1] + lag_range + 1] += 1
    lags[lag_range + 1] = 0
    lags /= np.sum(lags)
    return lags

def calc_recall_lags_by_pems(sub_events: np.ndarray, pem: np.ndarray, pem_med: float, lag_range: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate recall lags by PEMs (Perceptual Error Measures).

    This function computes the distribution of lags between subsequent events in `sub_events` based on their 
    corresponding PEM values. The lags are categorized into two groups: those with PEM values less than or equal 
    to `pem_med` and those with PEM values greater than `pem_med`.

    Args:
        sub_events (np.ndarray): Array of event indices.
        pem (np.ndarray): Array of PEM values corresponding to the events.
        pem_med (float): Median value of PEM to separate low and high PEM events.
        lag_range (int, optional): Range of lags to consider. Defaults to 5.

    Returns:
        np.ndarray: A normalized array representing the distribution of recall lags for low PEM events.
        np.ndarray: A normalized array representing the distribution of recall lags for high PEM events.
    """
    lags_low = np.zeros(2*lag_range + 3)
    lags_high = np.zeros(2*lag_range + 3)
    for i in range(1, len(sub_events)):
        if pem[sub_events[i]] <= pem_med:
            lags = lags_low
        else:
            lags = lags_high
        if sub_events[i] - sub_events[i-1] < -lag_range:
            lags[0] += 1
        elif sub_events[i] - sub_events[i-1] > lag_range:
            lags[-1] += 1
        else:
            lags[sub_events[i] - sub_events[i-1] + lag_range + 1] += 1
    lags_low[lag_range + 1] = 0
    lags_high[lag_range + 1] = 0
    lags_low /= np.sum(lags_low)
    lags_high /= np.sum(lags_high)
    return lags_low, lags_high

def lag_analysis_by_story(story: str, version: str = 'all', lag_range: int = 5) -> np.ndarray:
    """
    Perform lag analysis on a given story.
    This function calculates the recall lags for all sub-events in a story and returns the results as a numpy array.
    
    Args:
        story (str): The name of the story to analyze.
        version (str, optional): The version of the experiment data to analyze. Defaults to 'all'.
        lag_range (int, optional): The range of lags to consider. Defaults to 5.
    
    Returns:
        np.ndarray: A 2D numpy array where each row corresponds to the recall lags for a subject recall event.
    """
    all_sub_events = get_all_sub_events(story, version)
    
    all_sub_lags = np.zeros((len(all_sub_events), 2 * lag_range + 3))
    for i, sub_events in enumerate(all_sub_events):
        all_sub_lags[i] = calc_recall_lags(sub_events, lag_range)
    
    return all_sub_lags

def lag_analysis(lag_range: int = 10, version: str = 'all') -> np.ndarray:
    """
    Perform lag analysis on a set of stories and plot the results.
    
    Args:
        lag_range (int): The range of lags to analyze. Default is 10.
        version (str): The version of the experiment data to use. Default is 'all'.
    """
    all_stories = ALL_STORIES
    
    all_lags = np.empty((0, 2 * lag_range + 3))
    for story in all_stories:
        story_lags = lag_analysis_by_story(story, version, lag_range)
        all_lags = np.vstack((all_lags, story_lags))
    
    return all_lags

def figure_lag_analysis_single_exp_version(all_lags: np.ndarray, version: str, lag_range: int = 10):
    """
    Plot the results of lag analysis for a single version of the experiment.
    """
    plt.figure()
    
    plot_lag_analysis(all_lags, curve_color='blue', err_color='gray', lag_range=lag_range)
    
    plt.title(f'Recall Lags for {version}')
    
    plt.savefig(os.path.join(PRELIMINARY_RESULTS_PATH, 'lag_exp', f'lag_{version}.png'), dpi=300)
    
def figure_lag_analysis_two_exp_versions(all_lags1: np.ndarray, all_lags2: np.ndarray, version1: str, version2: str, lag_range: int = 10):
    """
    Plot the results of lag analysis for two versions of the experiment.
    """
    plt.figure()
    
    color1 = 'blue'
    color2 = 'red'
    
    plot_lag_analysis(all_lags1, curve_color=color1, err_color=color1, lag_range=lag_range, label=version1)
    plot_lag_analysis(all_lags2, curve_color=color2, err_color=color2, lag_range=lag_range, label=version2)
    
    ttest_ret = stats.ttest_ind(all_lags1[:, lag_range], all_lags2[:, lag_range], nan_policy='omit', equal_var=True)
    ttest_for = stats.ttest_ind(all_lags1[:, lag_range + 2], all_lags2[:, lag_range + 2], nan_policy='omit', equal_var=True)
    print(f'T-Test for {version1} and {version2}:')
    print(f'-1: t = {ttest_ret.statistic}, p = {ttest_ret.pvalue}, df = {ttest_ret.df}')
    print(f'+1: t = {ttest_for.statistic}, p = {ttest_for.pvalue}, df = {ttest_for.df}')
    
    plt.title('Recall Lags')
    plt.legend()
    
    plt.savefig(os.path.join(PRELIMINARY_RESULTS_PATH, 'lag_exp', f'lag_exp_comp.png'), dpi=300)

def plot_lag_analysis(all_lags: np.ndarray, curve_color: str = 'blue', err_color: str = 'gray', lag_range: int = 10, label: str = '', ax=None):
    """
    Plot the results of lag analysis.
    
    Args:
        all_lags (np.ndarray): A 2D numpy array representing the recall lags for each subject recall event.
        curve_color (str, optional): The color of the curve. Default is 'blue'.
        err_color (str, optional): The color of the error band. Default is 'gray'.
        lag_range (int, optional): The range of lags to consider. Default is 10.
        label (str, optional): The label for the curve. Default is an empty string.
    """
    if ax is None:
        ax = plt.gca()
    
    avg_lags = np.nanmean(all_lags, axis=0)
    err_lags = np.nanstd(all_lags, axis=0) / np.sqrt(all_lags.shape[0])
    
    x = np.arange(-lag_range-1, lag_range+2)
    dif = (avg_lags.shape[0] - x.shape[0]) // 2
    if dif > 0:
        avg_lags = avg_lags[dif:-dif]
        err_lags = err_lags[dif:-dif]
    ax.plot(x[x < 0], avg_lags[x < 0], color=curve_color, label=label)
    ax.plot(x[x > 0], avg_lags[x > 0], color=curve_color)
    
    
    ax.fill_between(x[x < 0], avg_lags[x < 0] - err_lags[x < 0], avg_lags[x < 0] + err_lags[x < 0], color=err_color, alpha=0.3)
    ax.fill_between(x[x > 0], avg_lags[x > 0] - err_lags[x > 0], avg_lags[x > 0] + err_lags[x > 0], color=err_color, alpha=0.3)
    
    ax.set_xlabel('Relative event number (lag)')
    ax.set_ylabel('Probability')
    

def lag_pem_analysis_by_story(story: str, pem_index: int, lag_range: int = 5, version: str='all', mode: str='end') -> tuple[np.ndarray, np.ndarray]:
    """
    Analyzes the lag of prediction error measures (PEMs) by story.
    This function calculates the recall lags for sub-events in a given story based on the PEMs at boundary points.
    It returns two arrays representing the low and high recall lags for each subject recall event.
    
    Args:
        story (str): The name of the story to analyze.
        pem_index (int): The index of the prediction error metric to use.
        lag_range (int, optional): The range of lags to consider. Default is 5.
        version (str, optional): The version of the experiment data to use. Default is 'all'.
        mode (str, optional): The mode of the recall performance (e.g., 'begin', 'end'). Default is 'begin'.
    Returns:
        all_sub_lags_low (numpy.ndarray): An array of shape (number of sub-events, 2 * lag_range + 3) representing the low recall lags.
        all_sub_lags_high (numpy.ndarray): An array of shape (number of sub-events, 2 * lag_range + 3) representing the high recall lags.
    """
    metric = lambda x: np.max(x)
    
    with open(os.path.join(TOPIC_MODEL_PATH, story, 'bpp_events.pkl'), 'rb') as f:
        _, bound_indices = pickle.load(f)
    
    all_sub_events = get_all_sub_events(story, version)
    
    pem = load_pred_errors(story, pem_index)
    
    if mode == 'begin':
        bound_indices = np.insert(bound_indices, 0, 0)
    elif mode == 'end':
        bound_indices = np.append(bound_indices, -1)
    
    bound_pems = extract_boundary_pem(bound_indices, pem, story, metric)
    med = np.median(bound_pems)
    
    all_sub_lags_low = np.zeros((len(all_sub_events), 2 * lag_range + 3))
    all_sub_lags_high = np.zeros((len(all_sub_events), 2 * lag_range + 3))
    for i, sub_events in enumerate(all_sub_events):
        all_sub_lags_low[i], all_sub_lags_high[i] = calc_recall_lags_by_pems(sub_events, bound_pems, med, lag_range)
    
    return all_sub_lags_low, all_sub_lags_high

def lag_pem_analysis(pem_index: int, lag_range: int = 10, version: str = 'all', mode: str='end') -> tuple[np.ndarray, np.ndarray]:
    """
    Perform lag analysis on the PEM (Prediction Error Measures) data across all stories.
    This function computes the average and error of lags for low and high PEM groups
    across a specified range of lags. It then plots the results with error bands.
    
    Args:
        pem_index (int): Index of the PEM to analyze.
        lag_range (int, optional): The range of lags to analyze. Defaults to 10.
        version (str, optional): The version of the experiment data to use. Defaults to 'all'.
        mode (str, optional): The mode of the recall performance (e.g., 'begin', 'end'). Defaults to 'begin'.
        
    Returns:
        np.ndarray: A 2D numpy array representing the low recall lags for each subject recall event.
        np.ndarray: A 2D numpy array representing the high recall lags for each subject recall event.
    """
    all_stories = ALL_STORIES
    
    all_lags_low = np.empty((0, 2 * lag_range + 3))
    all_lags_high = np.empty((0, 2 * lag_range + 3))
    for story in all_stories:
        story_lags_low, story_lags_high = lag_pem_analysis_by_story(story, pem_index, lag_range, version=version, mode=mode)
        all_lags_low = np.vstack((all_lags_low, story_lags_low))
        all_lags_high = np.vstack((all_lags_high, story_lags_high))
    
    return all_lags_low, all_lags_high

def figure_lag_pem_analysis(pem_index: int, all_lags_low: np.ndarray, all_lags_high: np.ndarray, lag_range: int = 10, version: str = 'all', ax=None):
    """
    Plot the results of lag analysis by PEM groups.
    """
    if ax is None:
        ax = plt.gca()
        _no_ax = True
    else:
        _no_ax = False
    
    color1 = 'blue'
    color2 = 'red'
    
    plot_lag_analysis(all_lags_low, curve_color=color1, err_color=color1, lag_range=lag_range, label='Low', ax=ax)
    plot_lag_analysis(all_lags_high, curve_color=color2, err_color=color2, lag_range=lag_range, label='High', ax=ax)
    
    if version != 'all':
        ax.set_title(f'Recall Lags by {PEMs[pem_index]} Groups for {version}')
    else:
        ax.set_title(f'Recall Lags by {PEMs[pem_index]} Groups')
    ax.legend()
    
    ttest_ret = stats.ttest_ind(all_lags_low[:, lag_range], all_lags_high[:, lag_range], nan_policy='omit', equal_var=True)
    ttest_for = stats.ttest_ind(all_lags_low[:, lag_range + 2], all_lags_high[:, lag_range + 2], nan_policy='omit', equal_var=True)
    print(f'T-Test for Low and High {PEMs[pem_index]}{f" in {version}" if version!="all" else ""}:')
    print(f'-1: t = {ttest_ret.statistic}, p = {ttest_ret.pvalue}, df = {ttest_ret.df}')
    print(f'+1: t = {ttest_for.statistic}, p = {ttest_for.pvalue}, df = {ttest_for.df}')

    if _no_ax:
        if version != 'all':
            plt.savefig(os.path.join(PRELIMINARY_RESULTS_PATH, 'lag_pem', f'lag_{PEMs[pem_index]}_{version}.png'), dpi=300)
        else:
            plt.savefig(os.path.join(PRELIMINARY_RESULTS_PATH, 'lag_pem', f'lag_{PEMs[pem_index]}.png'), dpi=300)
    
    
if __name__ == '__main__':
    all_lags = lag_analysis(version='all')
    figure_lag_analysis_single_exp_version(all_lags, 'all')
    
    lags_anyorder = lag_analysis(version='anyorder')
    lags_inorder = lag_analysis(version='inorder')
    figure_lag_analysis_two_exp_versions(lags_anyorder, lags_inorder, 'anyorder', 'inorder')

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for i in range(len(PEMs)):
        lags_low_pem, lags_high_pem = lag_pem_analysis(i)
        figure_lag_pem_analysis(i, lags_low_pem, lags_high_pem, ax=axes[i])
    fig.savefig(os.path.join(PRELIMINARY_RESULTS_PATH, 'lag_pem', 'lag_pem_comb.png'), dpi=300)
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    for i in range(len(PEMs)):
        for ei, v in enumerate(ONLINE_EXP_VERSIONS):
            lags_low_pem, lags_high_pem = lag_pem_analysis(i, version=v)
            fa = figure_lag_pem_analysis(i, lags_low_pem, lags_high_pem, version=v, ax=axes[ei, i])
    fig.savefig(os.path.join(PRELIMINARY_RESULTS_PATH, 'lag_pem', 'lag_pem_comb_by_version.png'), dpi=300)
    
    plt.show()
