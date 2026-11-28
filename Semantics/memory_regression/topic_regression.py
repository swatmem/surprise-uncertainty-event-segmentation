import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle
from typing import Callable
from scipy.special import logit # type: ignore
import statsmodels.formula.api as smf # type: ignore
import statsmodels.api as sm # type: ignore
from scipy import stats # type: ignore

sys.path.append('.')
from Semantics.topic_model.model_optimization import get_word_tokens_for_sentence
from Semantics.topic_model.subject_event_recall import calc_mean_recall_perf
from Constants import ALL_STORIES, PEMs, TOPIC_MODEL_PATH, PRED_ERR_RESULTS_PATH, MODEL_SIZE, MODEL_SORT, TIMESTAMP_PATH

def _prep_pred_errors(pred_errors, pred_index: int, drift: float = 0.03, pred_comb: list[int] | None = None, roll: int = 0) -> np.ndarray:
    if drift:
        pred_errors.calc_transient_increase(drift)
        pred = [pred_errors.Sur_tsi, pred_errors.Ent_tsi[1:], pred_errors.KLD_tsi, pred_errors.CE_tsi]
    else:
        pred = [pred_errors.Sur, pred_errors.Ent[1:], pred_errors.KLD, pred_errors.CE]

    if pred_comb is None:
        pred_data = pred[pred_index]
    else:
        pred_data = np.concatenate([pred[i][None, :] for i in pred_comb], axis=0)

    if roll:
        pred_data = np.roll(pred_data, roll, axis=0)

    return pred_data


def load_pred_errors(story: str, pred_index: int) -> np.ndarray:
    """
    Load prediction errors for a given story and prediction index.
    This function reads a pickle file containing prediction errors for a specified story
    and processes the errors based on the provided prediction index.
    
    Args:
        story (str): The name of the story for which prediction errors are to be loaded.
        pred_index (int): The index of the prediction to be processed.
        
    Returns:
        np.ndarray: An array of processed prediction errors.
    """
    pred_path = os.path.join(PRED_ERR_RESULTS_PATH, MODEL_SIZE, f'{story}_{MODEL_SORT}.pickle')
    
    with open(pred_path,'rb') as f:
        pred_errors = pickle.load(f)
    
    pred = _prep_pred_errors(pred_errors, pred_index)
    
    return pred

def plot_linear_regression(X, y, color='red'):
    """
    Plot a scatter plot of data points and a linear regression line.
    """

    # Fit a linear regression model using numpy's polyfit for simplicity
    coefficients = np.polyfit(X, y, 1)
    linear_fit = np.poly1d(coefficients)

    # Plot the linear regression line
    plt.plot(X, linear_fit(X), color=color, label='Linear fit')

    # Add labels and title
    plt.xlabel('X (Predictor)')
    plt.ylabel('y (Response)')
    plt.title('Linear Regression Visualization')
    plt.legend()
    
def test_slope(X, y, alpha=0.05):
    """
    Perform a t-test to determine if the slope of a linear regression model is significantly different from 0.
    """
    # Add a constant (intercept) to the model if X is 1D
    if X.ndim == 1:
        X = sm.add_constant(X)
    
    # Fit the linear regression model
    model = sm.OLS(y, X)
    results = model.fit()

    # Extract the slope (coefficient for X)
    slope = results.params[1]

    # Get the standard error for the slope
    slope_se = results.bse[1]

    # Perform a two-tailed t-test (H0: slope = 0, H1: slope != 0)
    t_statistic = slope / slope_se  # Test against 0 slope
    p_value_one_tailed = stats.t.sf(np.abs(t_statistic), df=results.df_resid)  # One-tailed p-value
    p_value_two_tailed = p_value_one_tailed * 2  # Convert to two-tailed p-value

    # Get the R-squared value
    r_squared = results.rsquared



    return {
        "slope": slope,
        "r_2": r_squared,
        "t_statistic": t_statistic,
        "p_value": p_value_two_tailed
    }

def test_slope_hierarchy(all_bound_pems: list[np.ndarray], all_recall_perf: list[np.ndarray]):
    """
    Test significance of slope for hierarchical linear regression.
    Args:
        all_bound_pems (list[np.ndarray]): Array of boundary PEMs for all stories.
        all_recall_perf (list[np.ndarray]): Array of recall performance values for all stories.
    """
    df = pd.DataFrame({
        'bound_pems': np.concatenate(all_bound_pems), 
        'recall_perf': np.concatenate(all_recall_perf), 
        'story': np.concatenate([[ALL_STORIES[i]] * len(all_bound_pems[i]) for i in range(len(all_bound_pems))])})
    
    model = smf.ols('recall_perf ~ bound_pems', df, groups=df['story'])
    result = model.fit()
    
    return result

def extract_boundary_pem(bound_indices: np.ndarray, pem: np.ndarray, story_name: str, metric: Callable) -> np.ndarray:
    """
    Extracts boundary Prediction Error Measures (PEM) for given boundary indices.
    Args:
        bound_indices (np.ndarray): A numpy array of boundary indices.
        pem (np.ndarray): A numpy array containing PEM values.
        story_name (str): The name of the story to retrieve sentence to token mappings.
        metric (Callable): A function to compute the metric on the PEM values for each boundary.
    Returns:
        np.ndarray: An array of computed metric values for each boundary.

    Note on alignment:
        token_map.json stores token spans in REFERENCE space (the audio-timestamp
        word list), while `pem` is in MEASURE space, which is shorter by
        `fix = len(ref_words) - len(pem)` because the first `fix` reference
        tokens have no prediction measures. The spans are therefore shifted by
        `fix` before slicing. Without this, every sentence window is offset and
        the extracted values come from the wrong tokens.
    """
    bound_pems = np.zeros(len(bound_indices))

    sent2token = get_word_tokens_for_sentence(story_name)

    with open(os.path.join(TIMESTAMP_PATH, f'{story_name}_timestamp.pickle'), 'rb') as f:
        ref_words = list(pickle.load(f)[0].wts['word'])
    fix = len(ref_words) - len(pem)

    for j, bound in enumerate(bound_indices):
        start, end = sent2token(bound)
        bound_pems[j] = metric(pem[max(0, start - fix):max(0, end - fix)])

    return bound_pems

def prep_story_recall_reg(pem_index: int, mode: str, pem_metric: str = 'max') -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    Prepares story-recall regression data by extracting prediction error metrics at story event boundaries.
    Args:
        pem_index (int): Index of the prediction error metric to use.
        mode (str): Mode for boundary indices adjustment. Can be 'begin' to insert a boundary at the start,
                    or 'end' to append a boundary at the end.
        pem_metric (str, optional): Metric to apply on prediction errors. Can be 'mean' or 'max'. Defaults to 'max'.
    Returns:
            all_bound_pems (list[np.ndarray]): Prediction error metrics at story event boundaries for all stories.
            all_recall_perf (list[np.ndarray]): Mean recall performance for each event in all stories.
    """
    all_stories = ALL_STORIES    
    
    if pem_metric == 'mean':
        metric = lambda x: np.mean(x)
    elif pem_metric == 'max':
        metric = lambda x: np.max(x)
    
    all_bound_pems = []
    all_recall_perf = []
    for i, story in enumerate(all_stories):
        with open(os.path.join(TOPIC_MODEL_PATH, story, 'bpp_events.pkl'), 'rb') as f:
            _, bound_indices = pickle.load(f)
            
        pem = load_pred_errors(story, pem_index)

        if mode == 'begin':
            bound_indices = np.insert(bound_indices, 0, 0)
        elif mode == 'end':
            bound_indices = np.append(bound_indices, -1)
        
        bound_pems = extract_boundary_pem(bound_indices, pem, story, metric)
        all_bound_pems.append(bound_pems)
        
        recall_perf, _ = calc_mean_recall_perf(story)
        recall_perf = logit(recall_perf)
        all_recall_perf.append(recall_perf)
    
    return all_bound_pems, all_recall_perf
    

def story_recall_reg(bound_pems: list[np.ndarray], recall_perf: list[np.ndarray], pem_label: str, mode: str) -> None:
    """
    Perform and plot linear regression between boundary PEMs and recall performance and test slope significance.
    Args:
        bound_pems (list[np.ndarray]): Array of boundary PEMs for all stories.
        recall_perf (list[np.ndarray]): Array of recall performance values for all stories.
        pem_label (str): Label for the PEMs to be used in the plot.
        mode (str): Mode of the recall performance (e.g., 'training', 'testing').
    """
    cmap = plt.get_cmap('winter')
    all_bound_pems = np.concatenate(bound_pems)
    all_recall_perf = np.concatenate(recall_perf)
    test_result = test_slope(all_bound_pems, all_recall_perf)
    
    plt.figure()
    for i in range(len(bound_pems)):
        plt.scatter(bound_pems[i], recall_perf[i], label=ALL_STORIES[i], color=cmap(i / len(bound_pems))) 
    plot_linear_regression(all_bound_pems, all_recall_perf)
    
    plt.title(f'{pem_label} vs Recall Performance in {mode} of events')
    plt.xlabel(f'{pem_label}')
    plt.ylabel('Recall Performance')
    plt.legend(loc='upper right')
    
    # test_result = test_slope(all_bound_pems, all_recall_perf)
    test_result = test_slope_hierarchy(bound_pems, recall_perf)
    beta = test_result.params['bound_pems']
    ste = test_result.bse['bound_pems']
    t_stat = test_result.tvalues['bound_pems']
    p_value = test_result.pvalues['bound_pems']
    
    print(test_result.summary())
    
    # re_cov = test_result.cov_re
    # group_var = re_cov.iloc[0, 0]
    # slope_var = re_cov.iloc[1, 1]
    # cov_intercept_slope = re_cov.iloc[0, 1]
    # correlation_coefficient = cov_intercept_slope / np.sqrt(group_var * slope_var)

    plt.text(0.14, 0.9, 
             f'Corr: {beta.round(3)} ± {ste.round(3)} \nT-stat: {t_stat.round(3)}\nP-value: {p_value.round(3)}', 
             ha='center', va='center', transform=plt.gca().transAxes)
    print(test_result)
    plt.tight_layout()
    plt.savefig(os.path.join('Semantics', 'memory_regression', 'results', f'{pem_label}_recall_{mode}.png'), dpi=300)
    plt.savefig(os.path.join('Semantics', 'memory_regression', 'results', f'{pem_label}_recall_{mode}.pdf'))

if __name__ == '__main__':
    for i in range(len(PEMs)):
        for mode in ['begin', 'end']:
            bound_pems, recall_perf = prep_story_recall_reg(i, mode)
            story_recall_reg(bound_pems, recall_perf, PEMs[i], mode)
    plt.show()