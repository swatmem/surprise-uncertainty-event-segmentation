import numpy as np
import pandas as pd
import os, sys
import random
import matplotlib.pyplot as plt # type: ignore
import pickle
from sklearn.base import BaseEstimator # type: ignore
from tqdm import tqdm # type: ignore
import concurrent.futures as cf

sys.path.append('.')
from Regression.linear_regression import construct, reg_fit, construct_exp
from Constants import ALL_STORIES, OFFLINE_BPP_PATH, ONLINE_BPP_PATH, PRED_ERR_RESULTS_PATH, MODEL_SIZE, PEMs, OFFLINE_CROSS_VAL_PATH, ONLINE_CROSS_VAL_PATH

def _prep_pred_errors(pred_errors, pred_index: int, drift: float = 0.03, pred_comb: list[int] | None = None, roll: int = 0) -> np.ndarray:
    """
    Prepare prediction errors for cross-validation.

    Args:
        pred_errors: The prediction errors object.
        pred_index (int): The index of the prediction to use.
        drift (float, optional): The drift value. Defaults to 0.03.
        pred_comb (list[int] | None, optional): The combination of predictions to use. Defaults to None.
        roll (int, optional): The number of rolls to apply to the prediction data. Defaults to 0.

    Returns:
        np.ndarray: The prepared prediction data.
    """
    if drift:
        pred_errors.calc_transient_increase(drift)
        pred = [pred_errors.Sur_tsi, pred_errors.Ent_tsi[1:], pred_errors.KLD_tsi, pred_errors.CE_tsi]
    else:
        pred = [pred_errors.Sur, pred_errors.Ent[1:], pred_errors.KLD, pred_errors.CE]

    if pred_comb is None:
        pred_data = pred[pred_index]
    else:
        pred_data = np.concatenate([pred[i][None, :] for i in pred_comb],axis=0)
    
    if roll:
        pred_data = np.roll(pred_data,roll,axis=0)
    
    return pred_data

def _feat_label_split(pred_data: np.ndarray, bp_data: np.ndarray, window_size: int, drift: float = 0.03):
    """
    Split the predictor data and the target data into input features and labels.

    Args:
        pred_data (np.ndarray): The predictor data.
        bp_data (np.ndarray): The target data.
        window_size (int): The size of the sliding window for constructing input features.
        drift (float, optional): The drift value. Defaults to 0.03.

    Returns:
        np.ndarray: The input features.
        np.ndarray: The labels.
    """
    x_indi, y_indi = construct(pred_data, bp_data, window_size)
    if drift == 0:
        x_indi = (x_indi - np.mean(x_indi, axis=0)) / np.std(x_indi, axis=0)
    y_indi = (y_indi - np.mean(y_indi)) / np.std(y_indi)
    return x_indi, y_indi

def story_cross_val(
        stories: list[str],
        test_story: str, 
        bp_path: str,
        pred_index: int, 
        sort: str = 'unsorted', 
        roll: int = 0, 
        window_size: int = 200, 
        alpha: float = 0.001, 
        drift: float = 0, 
        reg_type: str = 'Lasso',
        pred_comb: list[int] | None = None,
        parallel_mode: bool = False,
        display: bool = False
    ):
    """
    Perform cross-validation for a given story using linear regression.

    Args:
        stories (list[str]): The list of stories to perform cross-validation on.
        test_story (str): The name of the story to perform cross-validation on.
        bp_path (str): The path to the button press data.
        pred_index (int): The index of the prediction measure to use. 
                0: Surprisal, 1: Entropy, 2: KL Divergence, 3: Cross Entropy
        sort (str, optional): The sorting order of the prediction measure. Defaults to 'unsorted'.
        null (int, optional): The shift for null test. Defaults to 0.
        window_size (int, optional): The size of the sliding window used to construct the feature matrix. Defaults to 200.
        alpha (float, optional): The regularization strength of the Lasso regression. Defaults to 0.001.
        drift (float, optional): The amount of drift to correct for in the prediction measure. Defaults to 0.
        reg_type (str, optional): The type of regression model to use. Defaults to 'Lasso'.
    """
    # test_story = 'Desirees_Baby'
    save_name = f'{test_story}_{sort}.pickle'

    if test_story not in stories: raise ValueError(f'Invalid story name: {test_story}')

    print(f'Regression for {test_story}')

    clf: BaseEstimator = None
    _x_train, _y_train = [], []
    for story_name in random.sample(stories, len(stories)):
        story_bp_path = os.path.join(bp_path,f'{story_name}.txt')
        pred_path = os.path.join(PRED_ERR_RESULTS_PATH, MODEL_SIZE, f'{story_name}_{sort}.pickle')

        bp_data = np.loadtxt(story_bp_path)

        with open(pred_path,'rb') as f:
            pred_errors = pickle.load(f)

        pred_data = _prep_pred_errors(pred_errors, pred_index, drift, pred_comb, roll)


        # bp_data = bp_data[bp_data.shape[0]-pred_data.shape[0]:]

        if story_name == test_story:
            x_test, y_test = _feat_label_split(pred_data,bp_data,window_size,drift)
        else:
            x_indi, y_indi = _feat_label_split(pred_data,bp_data,window_size,drift)
            _x_train.append(x_indi)
            _y_train.append(y_indi)

    x_train = np.concatenate(_x_train,axis=0)
    y_train = np.concatenate(_y_train,axis=0)
    
    x_train = x_train.reshape(x_train.shape[0],-1)
    x_test = x_test.reshape(x_test.shape[0],-1)

    clf = reg_fit(x_train,y_train,alpha,clf,type=reg_type)
    R2 = clf.score(x_test,y_test)
    corr = np.corrcoef(clf.predict(x_test),y_test)[0,1]
    if display: print(f"Cross validation\n     R2 Score: {R2}\n  Correlation: {corr}")

    # Save model
    if not roll and pred_comb is None and not parallel_mode:
        with open(os.path.join('Regression','model',save_name),'wb') as f:
            pickle.dump({'clf':clf,'window_size':window_size, 'R2': R2},f)

    return R2, corr

def calc_all_corr():
    exp = 'online'
    all_stories = ALL_STORIES
    # all_stories.remove('Scenario_49')
    if exp == 'offline':
        bp_path = OFFLINE_BPP_PATH
        save_path = OFFLINE_CROSS_VAL_PATH
    elif exp == 'online':
        bp_path = ONLINE_BPP_PATH
        save_path = ONLINE_CROSS_VAL_PATH

    if not os.path.exists(save_path): os.makedirs(save_path)

    # pred_index = 2
    roll = 0
    window_size_group = [1,15,20,50,100,150,200]
    for window_size in window_size_group:
        print(f'{"Window Size":=^30}')
        result = pd.DataFrame(columns=all_stories,index=PEMs)
        for pred_index in range(4):
            print(f'{PEMs[pred_index]:-^30}')
            for story in all_stories:
                R2,corr = story_cross_val(
                    all_stories, 
                    story, 
                    bp_path,
                    pred_index, 
                    alpha=0.001, 
                    window_size=window_size, 
                    drift=0.03, 
                    reg_type='Lasso',
                    roll=roll,
                    display=True
                    )
                result.loc[PEMs[pred_index],story] = corr
        for PEM in PEMs:
            result.at[PEM,'mean'] = np.mean(result.loc[PEM,:])
        if not roll:
            result.to_csv(os.path.join(save_path,f'pred_correlation_{window_size}.csv'))
        else:
            result.to_csv(os.path.join(save_path,f'pred_correlation_{window_size}_null.csv'))

    pred_comb = [0,1]
    print(f'{"Combined":-^30}')
    print(f'{[PEMs[i] for i in pred_comb]}')
    for story in all_stories:
        story_cross_val(all_stories, story, bp_path, 0, alpha=0.001, window_size=15, drift=0.03, reg_type='Lasso', pred_comb=pred_comb, display=True)

def calc_significance(arr, x):
    """Counts the number of elements in a sorted array that are greater than a given value."""
    arr = sorted(arr)
    low = 0
    high = len(arr) - 1

    while low <= high:
        mid = (low + high) // 2
        if arr[mid] <= x:
            low = mid + 1
        else:
            high = mid - 1
    return low/len(arr)

class ParallelHelper():
    def __init__(self, all_stories, null_range, bp_path) -> None:
        self.all_stories = all_stories
        self.null_range = null_range
        self.bp_path = bp_path

    def _parallel_helper(self, roll_dist):
        corrs = np.zeros((5,len(self.all_stories)))
        corrs[0,:] = roll_dist
        for pred_index in range(4):
            for story in self.all_stories:
                R2,corr = story_cross_val(
                    self.all_stories, 
                    story, 
                    self.bp_path,
                    pred_index, 
                    alpha=0.001, 
                    window_size=self.window_size, 
                    drift=0.03, 
                    reg_type='Lasso',
                    roll=roll_dist,
                    parallel_mode=True
                )
                corrs[pred_index+1,self.all_stories.index(story)] = corr
        return corrs
    

    def _parallel_helper2(self, window_size):
            results = np.zeros((self.null_range*2+1,5,len(self.all_stories)))
            index = 0
            self.window_size = window_size
        
            with cf.ProcessPoolExecutor(20) as executor:
                outputs = executor.map(self._parallel_helper, range(-self.null_range, self.null_range+1))

            for output in outputs:
                results[index,:,:] = output
                index += 1
            return results


def null_test(*args, **kwargs):
    exp = 'online'
    all_stories = ALL_STORIES
    # all_stories.remove('Scenario_49')
    if exp == 'offline':
        bp_path = OFFLINE_BPP_PATH
        save_path = OFFLINE_CROSS_VAL_PATH
    elif exp == 'online':
        bp_path = ONLINE_BPP_PATH
        save_path = ONLINE_CROSS_VAL_PATH
    if not os.path.exists(save_path): os.makedirs(save_path)

    null_range = 500
    window_size_group = [1,5,10,15,20,50,100,150,200]

    print(os.cpu_count())
    
    try:
        window_size = kwargs['window_size']
    except KeyError:
        window_size = 15

    para = ParallelHelper(all_stories, null_range, bp_path)

    all_corr = para._parallel_helper2(window_size)
    all_corr = np.nanmean(all_corr, axis=2)
    real_corr = all_corr[null_range,:]
    null_corr = np.delete(all_corr,null_range,axis=0)
    print(null_corr, real_corr, '\n')

    print(f'{window_size=}')
    for pred_index in range(4):
        print(f'{PEMs[pred_index]} Percentage: {calc_significance(null_corr[:,pred_index+1],real_corr[pred_index+1])}')
    print()
    
    peaks = np.zeros((4,30,2),dtype=np.float32)
    for pred_index in range(4):
        index = 0
        for peak in np.argsort(all_corr[:,pred_index+1])[::-1][:30]:
            peaks[pred_index,index,:] = np.array([int(all_corr[peak,0]),all_corr[peak,pred_index+1]])
            index += 1
        print(f'{PEMs[pred_index]} Peak at: {peaks[pred_index,:10,:]}')

    
    np.savetxt(os.path.join(save_path,f'null_test_{window_size}.csv'),np.concatenate((real_corr[None,:],null_corr), axis=0),delimiter=',')
    np.savetxt(os.path.join(save_path,f'null_test_{window_size}_peaks.txt'),peaks.reshape(-1,2),delimiter=',')
    

if __name__ == '__main__':
    calc_all_corr()
    # null_test(window_size=10)