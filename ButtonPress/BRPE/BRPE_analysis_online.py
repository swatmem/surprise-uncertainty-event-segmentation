from typing import Any
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt  # type: ignore
import seaborn as sns  # type: ignore
import os, sys, pdb
import pickle
import time
import concurrent.futures as cf
from scipy import stats  # type: ignore
from statsmodels.stats.multitest import fdrcorrection # type: ignore

sys.path.append(".")
from ButtonPress.graphing import *  # type: ignore
from ButtonPress.BP_Word_align.button_press import find_word_of_BP  # type: ignore
from Prediction_Error.visualization import make_subplot
from ButtonPress.BRPE.BRPE_analysis import *
from Constants import *



def start_msg_online( 
    stories, model_size, sort, window, roll, tsi_shift, ignore, by_story, significance
):
    """Welcome message for running the program and list out important parameters."""
    print(
        f"""
----BRPE Analysis----
Analysis mode: Online
Stories: {stories}
Model size: {model_size}
Surprise sorted?: {sort}
Window: {window}
Null test: {"False" if not roll else f"True, roll = {roll}"}
Transient increase?: {"False" if not tsi_shift else f"True, shift = {tsi_shift}"}
Ignore data with insufficient side dimension?: {ignore}
By story?: {by_story}
Show significance?: {significance}
"""
    )


def calc_story_BRPE_online(
    story: str,
    exclude: list[str],
    model_size: str,
    timestamp_path: str,
    data_path: str,
    random_seed_path: str,
    pred_path: str,
    sort: str,
    save_path: str,
    window: int = 50,
    by_story: bool = False,
    ignore: bool = False,
    roll: int = 0,
    shift: float = 0,
    exp: str = "online",
) -> np.ndarray:
    """
    Calculate the BRPE (Brain-Response Prediction Error) for a given story using online data.

    Args:
        story (str): The name of the story.
        exclude (list[str]): List of participant ids to exclude.
        model_size (str): The size of the model.
        timestamp_path (str): The path to the timestamp file.
        data_path (str): The path to the data file.
        random_seed_path (str): The path to the random seed file.
        pred_path (str): The path to the prediction file.
        sort (str): The sorting method.
        save_path (str): The path to save the results.
        window (int, optional): The size of the window. Defaults to 50.
        by_story (bool, optional): Whether to calculate by story. Defaults to False.
        ignore (bool, optional): Whether to ignore certain conditions. Defaults to False.
        roll (int, optional): The rolling value. Defaults to 0.
        shift (float, optional): The shifting value. Defaults to 0.
        exp (str, optional): The experiment type. Defaults to "online".

    Returns:
        np.ndarray: The BRPE values.
    """
    print(f"\n----Story: {story}----")
    global NUM_PRED_MEASURES

    get_index = get_index_func(ONLINE_EXP_INDEX_PATH) # type: ignore

    story_data = load_data(data_path, [story], exclude=exclude, exp=exp, override=True) # type: ignore

    get_trial = get_story_index_func(  # type: ignore
        ONLINE_EXP_ORDER_PATH,
        ONLINE_EXP_INDEX_PATH,
        exp=exp)

    BRPE = np.zeros((len(story_data), NUM_PRED_MEASURES, 2 * window + 1))
    
    helper = _ParallelCalcBRPEOnline(
        get_index(story),
        story,
        pred_path,
        timestamp_path,
        sort,
        window,
        False,
        ignore,
        roll,
        shift,
        get_trial
    )

    with cf.ThreadPoolExecutor() as executor:
        results = list(executor.map(helper, story_data))
    
    for i in range(len(results)):
        BRPE[i] += results[i]
    
    if not roll and not shift:
        np.savetxt(os.path.join(save_path,model_size,'story-result',f"{story}_BRPE.txt"), BRPE)

    return BRPE

class _ParallelCalcBRPEOnline:
    """
    Class for parallel calculation of BRPE online.
    """
    def __init__(self, *args) -> None:
        (
            self.story_index,
            self.story_name,
            self.pred_path,
            self.timestamp_path,
            self.sort,
            self.window,
            self.by_story,
            self.ignore,
            self.roll,
            self.shift,
            self.get_trial) = args
    
    def __call__(self, input):
        sub_num, data = input
        print(f"Subject {sub_num}")
        trial, gender = self.get_trial(sub_num, self.story_name)
        return calc_BRPE(
            data,
            self.story_index,
            self.story_name,
            trial,
            gender,
            self.pred_path,
            self.timestamp_path,
            self.sort,
            self.window,
            by_story=self.by_story,
            ignore=self.ignore,
            roll=self.roll,
            shift=self.shift)
    
class _ParallelCalcBRPEStoryOnline:
    """
    Class for parallel calculation of BRPE story online.
    """
    def __init__(self, *args) -> None:
        (
            self.exclude,
            self.model_size,
            self.timestamp_path,
            self.data_path,
            self.random_seed_path,
            self.pred_path,
            self.sort,
            self.save_path,
            self.window,
            self.by_story,
            self.ignore,
            self.roll,
            self.shift) = args
    
    def __call__(self, story):
        return calc_story_BRPE_online(
            story,
            self.exclude,
            self.model_size,
            self.timestamp_path,
            self.data_path,
            self.random_seed_path,
            self.pred_path,
            self.sort,
            self.save_path,
            self.window,
            by_story=self.by_story,
            ignore=self.ignore,
            roll=self.roll,
            shift=self.shift
        )
        


def calc_group_BRPE_online(
    stories: list[str],
    exclude: dict[str, list[str]],
    num_subs: int,
    model_size: str,
    timestamp_path: str,
    data_path: str,
    random_seed_path: str,
    pred_path: str,
    sort: str,
    save_path: str,
    window: int = 50,
    by_story: bool = False,
    ignore: bool = False,
    roll: int = 0,
    shift: float = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate the group-level BRPE (Between-Run Prediction Error) online for a given set of stories.
    
    Args:
        stories (list[str]): List of story names.
        exclude (list[str]): List of participant ids to exclude.
        num_subs (int): Number of subjects.
        model_size (str): Model size.
        timestamp_path (str): Path to the timestamp file.
        data_path (str): Path to the data file.
        random_seed_path (str): Path to the random seed file.
        pred_path (str): Path to the prediction file.
        sort (str): Sorting method.
        save_path (str): Path to save the results.
        window (int, optional): Window size. Defaults to 50.
        by_story (bool, optional): Flag to calculate BRPE by story. Defaults to False.
        ignore (bool, optional): Flag to ignore certain conditions. Defaults to False.
        roll (int, optional): Rolling window size. Defaults to 0.
        shift (float, optional): Shift value. Defaults to 0.
    
    Returns:
        tuple[np.ndarray, np.ndarray]: A tuple containing the calculated BRPE values and p-values.
    """
    
    num_stories = len(stories)
    all_BRPE = np.zeros((num_stories, num_subs, NUM_PRED_MEASURES, 2*window+1))

    helper = _ParallelCalcBRPEStoryOnline(
        exclude,
        model_size,
        timestamp_path,
        data_path,
        random_seed_path,
        pred_path,
        sort,
        save_path,
        window,
        by_story,
        ignore,
        roll,
        shift
    )

    with cf.ThreadPoolExecutor(max_workers=5) as executor:
        results = list(executor.map(helper, stories))

    for i in range(len(results)):
        all_BRPE[i] = results[i]

    all_BRPE[np.isnan(all_BRPE)] = 0
    
    if by_story:
        all_BRPE_by_story = np.mean(all_BRPE, axis=1)
        x = np.arange(-window, window+1)
        for i in range(num_stories):
            BRPE_story = all_BRPE_by_story[i]
            plt.figure()
            plt.title(stories[i])
            plt.axhline(y=0.0,color='black',linestyle='-',linewidth=1)
            for j in range(NUM_PRED_MEASURES):
                plt.plot(x, BRPE_story[j], label=PEMs[j])
            plt.legend()
            plt.savefig(os.path.join(save_path, model_size, f"{stories[i]}_BRPE_{sort}_window{window}.pdf"))

    all_BRPE = all_BRPE.reshape(num_stories*num_subs, NUM_PRED_MEASURES, 2*window+1)
    
    if not roll:
        pickle.dump(all_BRPE, open(os.path.join(save_path, model_size, "all_BRPE.pkl"), "wb"))

    tvalue, pvalue = stats.ttest_1samp(all_BRPE, 0, axis=0)
    pvalue = np.array(pvalue)
    
    if not os.path.isdir(os.path.join(save_path, model_size, 'sub-result')):
        os.makedirs(os.path.join(save_path, model_size, 'sub-result'))
    
    for i in range(all_BRPE.shape[0]):
        np.savetxt(os.path.join(save_path, model_size, 'sub-result', f'sub-{i:03d}_BRPE.csv'), all_BRPE[i, :, :], delimiter=',')

    all_BRPE = np.sum(all_BRPE, axis=0) / num_stories / num_subs

    # pvalue = np.zeros((NUM_PRED_MEASURES, 2*window+1))
    # for i in range(NUM_PRED_MEASURES):
    #     for j in range(2*window+1):
    #         pvalue[i,j] = stats.ttest_1samp(np.concatenate((all_BRPE[i, 0:j], all_BRPE[i, j+1:])), all_BRPE[i,j]).pvalue

    if not roll:
        np.savetxt(os.path.join(save_path,model_size,"average_BRPE.txt"), all_BRPE)
    

    return all_BRPE, pvalue


def main_online(data_path: str, *args, **kwargs):
    timestamp_path = TIMESTAMP_PATH
    random_seed_path = ONLINE_EXP_RANDOM_SEED_PATH
    pred_path = PRED_ERR_RESULTS_PATH
    save_path = os.path.join(ONLINE_PLOT_PATH, "BRPE_result")

    stories = ALL_STORIES
    measures = PEMs
    # stories = ['Scenario_49']
    exclude = ONLINE_SEG_EXCLUDE_BY_STORY # type: ignore
    num_subs = ONLINE_NUM_SUB
    model_size = MODEL_SIZE
    sort = MODEL_SORT  # Whether the surprise measures are sorted
    window: int = 50  # The number of samples on each side of the button press
    ignore: bool = True  # ignore the button press on words with insufficient measures (< window) on the side
    roll: int = 0  # roll distance of the prediction error measures for null test
    tsi_shift: float = 0.03  # shift of the prediction error measures for transient increase calculation
    by_story: bool = False  # whether to calculate BRPE by story
    fmt: str = "pdf"  # figure format
    significance: bool = True  # whether to plot significance

    SKIP = False

    if not SKIP:
        if not os.path.isdir(os.path.join(save_path, model_size)):
            os.mkdir(os.path.join(save_path, model_size))

        start_msg_online(stories, model_size, sort, window, roll, tsi_shift, ignore, by_story, significance)
        time.sleep(4)

        BRPE, pvalue = calc_group_BRPE_online(
            stories,
            exclude,
            num_subs,
            model_size,
            timestamp_path,
            data_path,
            random_seed_path,
            os.path.join(pred_path, model_size),
            sort,
            save_path,
            window,
            ignore=ignore,
            roll=roll,
            shift=tsi_shift,
            by_story=by_story,
        )

        with open('__pycache__/.BRPEcache.pkl', 'wb') as f:
            pickle.dump((BRPE, pvalue), f)
    else:
        with open('__pycache__/.BRPEcache.pkl', 'rb') as f:
            BRPE, pvalue = pickle.load(f)

    plt.figure()
    palette = sns.color_palette("muted")
    plt.rcParams['axes.prop_cycle'] = plt.cycler(color=palette)
    x = np.arange(-window, window+1)
    plt.axhline(y=0.0,color='black',linestyle='-',linewidth=1)
    for i in range(NUM_PRED_MEASURES):
        plt.plot(x, BRPE[i], label=measures[i])
    plt.legend()
    plt.title(f'Boundary-Related Prediction Error (shift={tsi_shift})')
    plt.xlabel('Word Position')
    plt.savefig(os.path.join(save_path, model_size, f"BRPE_{sort}_window{window}.{fmt}"))

    for i in range(NUM_PRED_MEASURES):
        plt.figure()
        plt.axhline(y=0.0,color='black',linestyle='-',linewidth=1)
        plt.plot(x, BRPE[i], label=measures[i])
        plt.ylim(-0.03, 0.09)
        plt.title(measures[i])
        plt.xlabel("Word Position")
        rejected, corrected_p_values = fdrcorrection(pvalue[i], alpha=0.001, method='negcorr')
        plt.fill_between(x, -1, 1, where=corrected_p_values < 0.001, facecolor='lightblue')
        plt.savefig(os.path.join(save_path, model_size, f"BRPE_{sort}_window{window}_{measures[i]}.{fmt}"))
    
    plt.figure()
    for i,row in enumerate(pvalue):
        rejected, corrected_p_values = fdrcorrection(row, alpha=0.001, method='indep')
        # sig_x = corrected_p_values < 0.001
        plt.plot(x[rejected], BRPE[i][rejected], 'o', label=measures[i])

    plt.legend()


    plt.show()

if __name__ == "__main__":
    data_path = ONLINE_SEG_DATA_PATH
    main_online(data_path)