from typing import Any
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt # type: ignore
import seaborn as sns # type: ignore
import os, sys, pdb
import pickle
import time
import concurrent.futures as cf
from scipy import stats # type: ignore
import seaborn as sns

sys.path.append(".")
from ButtonPress.graphing import * # type: ignore
from ButtonPress.BP_Word_align.button_press import find_word_of_BP # type: ignore
from Prediction_Error.visualization import make_subplot
from Prediction_Error.CalcPredMeasures import TransientSurprise
from Constants import *

NUM_PRED_MEASURES = 3

def start_msg(sub_start, sub_end, exclude, model_size, sort, window, roll, tsi_shift, ignore, by_story,significance):
    """ Welcome message for running the program and list out important parameters. """
    print(
f"""
----BRPE Analysis----
Analysis mode: In-person
Subjects: {sub_start} - {sub_end} (excluding {exclude})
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

def get_BRPE_window(index: int, pv: np.ndarray, window: int = 50, ignore: bool = False) -> np.ndarray | bool:
    """
    Returns the boundary-related prediction error (BRPE) window for a given index and prediction error measure.

    Args:
        index (int): The index of the button press.
        pv (numpy.ndarray): The prediction error measure.
        window (int, optional): The size of the window in samples. Defaults to 50.
        ignore (bool, optional): Whether to ignore button presses on words with insufficient measures on the side. Defaults to False.

    Returns:
        numpy.ndarray: A 2*window+1 array containing the BRPE window.
    """
    output = np.zeros(2 * window + 1)
    output[window] = pv[index]
    if index > window:
        output[:window] += pv[index - window : index]
    elif not ignore:
        output[window - index : window] += pv[:index]
    else:
        return False

    if index < pv.shape[0] - window:
        output[window + 1 :] += pv[index + 1 : index + window + 1]
    elif not ignore:
        output[window + 1 : window + pv.shape[0] - index] += pv[index + 1 :]
    else:
        return False

    # output -= output[window]
    return output

def calc_BRPE(
        data: pd.DataFrame,
        story_index: int,
        story_name: str,
        trial: int,
        gender: int,
        pred_path: str,
        timestamp_path: str,
        sort: str,
        window: int,
        by_story: bool,
        ignore: bool,
        roll: int,
        shift: float
) -> np.ndarray:
    """
    Calculate the Button-Related Prediction Error (BRPE) for a given set of parameters.

    Args:
        data (pd.DataFrame): The input data.
        story_index (int): The index of the story.
        story_name (str): The name of the story.
        trial (int): The trial number.
        gender (int): The gender.
        pred_path (str): The path to the prediction data.
        timestamp_path (str): The path to the timestamp data.
        sort (str): The sorting method.
        window (int): The window size.
        by_story (bool): Flag indicating whether to calculate BRPE by story.
        ignore (bool): Flag indicating whether to ignore certain values.
        roll (int): The roll value for null test.
        shift (float): The shift value for transient increase.

    Returns:
        np.ndarray: The calculated BRPE.

    Raises:
        ValueError: If the shift value is invalid.
    """
    if not by_story:
        BRPE = np.zeros((NUM_PRED_MEASURES, 2 * window + 1))
    else:
        BRPE = np.zeros((5, NUM_PRED_MEASURES, 2 * window + 1))

    with open(os.path.join(timestamp_path, f"{story_name}_timestamp.pickle"), "rb") as file:
        audio_ts = pickle.load(file)

    with open(os.path.join(pred_path, f"{story_name}_{sort}.pickle"), "rb") as file:
        pred = pickle.load(file)
    
    # Null test by shifting the prediction error measures
    if roll:
        pred.Sur = np.roll(pred.Sur, roll,axis=0)
        pred.Ent = np.roll(pred.Ent, roll,axis=0)
        pred.CE = np.roll(pred.CE, roll,axis=0)
        pred.KLD = np.roll(pred.KLD, roll,axis=0)

    if shift == 0:
        # pred_measures = [pred.Sur,pred.Ent[1:], pred.CE, pred.KLD]
        pred_measures = [pred.Sur,pred.Ent[1:], pred.KLD]
    elif shift > 0:
        pred.calc_transient_increase(shift)
        # pred_measures = [pred.Sur_tsi,pred.Ent_tsi[1:], pred.CE_tsi, pred.KLD_tsi]
        pred_measures = [pred.Sur_tsi,pred.Ent_tsi[1:], pred.KLD_tsi]
    else:
        raise ValueError('Invalid transient increase shift value.')
    
    (bp_index,) = np.nonzero(find_word_of_BP(data, audio_ts[gender], trial, -1))

    fix = len(audio_ts[gender].wts['word']) - len(pred.Sur)
    
    # print(pred_measures[1][:10], "\n", pred_measures[2][:10])
    count = 0
    for i in bp_index:
        for j, pv in enumerate(pred_measures):
            bp_ard = get_BRPE_window(i - fix, pv, window,ignore)
            if isinstance(bp_ard,bool):
                continue
            elif not by_story:
                BRPE[j] += bp_ard - np.mean(pv)
            else:
                BRPE[story_index, j, :] += bp_ard - np.mean(pv)
        count += 1

    return BRPE/count

def calc_sub_BRPE(
    sub_num: int,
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
    exp: str = 'offline'
) -> np.ndarray:
    """
    Calculates the subject-specific boundary-related prediction error (BRPE).

    Args:
        sub_num (int): The subject number.
        model_size (str): The size of the gpt2 model used to generate the prediction error measures.
        timestamp_path (str): The path to the timestamp file.
        data_path (str): The path to the data file.
        random_seed_path (str): The path to the random seed file.
        pred_path (str): The path to the prediction file.
        sort (str): Whether the surprise measures are sorted.
        save_path (str): The path to save the BRPE result.
        window (int, optional): The size of the window in samples. Defaults to 50.
        by_story (bool, optional): Whether to calculate BRPE by story. Defaults to False.
        ignore (bool, optional): Whether to ignore button presses on words with insufficient measures on the side. Defaults to False.
        roll (int, optional): The rolling distance of the prediction error measures for null test. Defaults to 0.
        shift (float, optional): Whether calculate the transient increase of the prediction error measures with specified shift. Defaults to 0 without calculation.

    Returns:
        numpy.ndarray: A num_pred_measures x (2*window+1) array containing the BRPE for each channel, where num_pred_measures stands for num of prediction error measures.
    """
    print(f"\n----Subject {sub_num:03}----")
    global NUM_PRED_MEASURES

    get_trial = get_story_index_func( # type: ignore
        OFFLINE_EXP_ORDER_PATH,
        OFFLINE_EXP_INDEX_PATH,
        exp=exp
    )

    order = get_order(OFFLINE_EXP_ORDER_PATH)[sub_num]

    get_name = get_name_func(OFFLINE_EXP_INDEX_PATH)

    if not by_story:
        BRPE = np.zeros((NUM_PRED_MEASURES, 2 * window + 1))
    else:
        BRPE = np.zeros((5, NUM_PRED_MEASURES, 2 * window + 1))

    sub_data = load_data(data_path, sub_num, sub_num, exp=exp) # type: ignore

    count = 0
    for idx in range(1, 5):
        # print(get_trial(idx,story_name))
        story_index = order[idx - 1]
        _, df = sub_data[0]
        data = df.loc[df["Trial"] == idx, :]
        story_name = get_name(order[idx - 1])
        _, gender = get_trial(sub_num, story_name)
        print(story_name, gender)

        BRPE += calc_BRPE(
            data,
            story_index,
            story_name,
            idx,
            gender,
            pred_path,
            timestamp_path,
            sort,
            window,
            by_story,
            ignore,
            roll,
            shift
        )
    
    BRPE /= 4
    if not roll and not shift and not by_story:
        np.savetxt(os.path.join(save_path,model_size,'sub-result',f"sub-{sub_num:03}_BRPE.txt"), BRPE)
    return BRPE

class ParallelHelper:
    """
    Helper class for parallel processing of BRPE analysis.
    """
    def __init__(self, *args):
        if len(args) != 13: 
            print(len(args))
            raise ValueError("Invalid number of arguments.")
        (
            self.exclude,
            self.model_size ,
            self.timestamp_path, 
            self.data_path, 
            self.random_seed_path, 
            self.pred_path, 
            self.sort, 
            self.save_path, 
            self.window, 
            self.by_story, 
            self.roll, 
            self.ignore, 
            self.shift ) = args
        
    
    def __call__(self, sub_num):
        if sub_num in self.exclude:
            return np.zeros((NUM_PRED_MEASURES, 2*self.window+1))
        else:
            return calc_sub_BRPE(sub_num, 
                                 self.model_size, 
                                 self.timestamp_path, 
                                 self.data_path, 
                                 self.random_seed_path, 
                                 self.pred_path,
                                 self.sort, 
                                 self.save_path, 
                                 self.window, 
                                 by_story=self.by_story, 
                                 roll=self.roll, 
                                 ignore=self.ignore, 
                                 shift=self.shift
                                 )
    

def calc_group_BRPE(
    sub_start: int,
    sub_end: int,
    exclude: list,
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
    shift: float = 0
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculates the group boundary-related prediction error (BRPE) for a range of subjects.

    Args:
        sub_start (int): The starting subject number.
        sub_end (int): The ending subject number.
        exclude (list): A list of subject numbers to exclude.
        model_size (str): The size of the gpt2 model used to generate the prediction error measures.
        timestamp_path (str): The path to the timestamp file.
        data_path (str): The path to the data file.
        random_seed_path (str): The path to the random seed file.
        pred_path (str): The path to the prediction file.
        sort (str): Whether the surprise measures are sorted.
        save_path (str): The path to save the BRPE result.
        window (int, optional): The size of the window in samples. Defaults to 50.
        by_story (bool, optional): Whether to calculate BRPE by story. Defaults to False.
        ignore (bool, optional): Whether to ignore button presses on words with insufficient measures on the side. Defaults to False.
        roll (int, optional): The rolling distance of the prediction error measures for null test. Defaults to 0.
        transient_increase_shift (float, optional): Whether calculate the transient increase of the prediction error measures with specified shift. Defaults to 0 without calculation.

    Returns:
        numpy.ndarray: A num_pred_measures x (2*window+1) array containing the BRPE for each channel, where num_pred_measures stands for num of prediction error measures.
    """
    num_sub = sub_end - sub_start + 1
    if not by_story:
        all_BRPE = np.zeros((num_sub, NUM_PRED_MEASURES, 2*window+1))
    else:
        all_BRPE = np.zeros((num_sub, 5, NUM_PRED_MEASURES, 2*window+1))

    helper = ParallelHelper(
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
        roll,
        ignore,
        shift
    )
    
    with cf.ProcessPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(helper, range(sub_start, sub_end + 1)))

    for i in range(len(results)):
        all_BRPE[i] += results[i]

    # for sub_num in range(sub_start, sub_end + 1):
    #     all_BRPE += process_subject(sub_num)

    # all_BRPE -= np.tile(all_BRPE[:,window][:,np.newaxis],2*window+1)

    # if not by_story:
    #     all_BRPE -= np.tile(np.mean(all_BRPE[:,:,:],axis=2)[:,:,np.newaxis],2*window+1)
    # else:
    #     all_BRPE -= np.tile(np.mean(all_BRPE[:,:,:,:],axis=3)[:,:,:,np.newaxis],2*window+1)
    
    # Excluded subjects are zero placeholder rows; keep them out of the t-test
    keep = [i for i, sub_num in enumerate(range(sub_start, sub_end + 1)) if sub_num not in exclude]
    tvalue, pvalue = stats.ttest_1samp(all_BRPE[keep],0,axis=0)

    sub_BRPE = all_BRPE
    all_BRPE = np.sum(all_BRPE,axis=0)
    all_BRPE /= sub_end - sub_start + 1 - len(exclude)

    if not roll and not shift and not by_story:
        np.savetxt(os.path.join(save_path,model_size,"average_BRPE.txt"), all_BRPE)
    return all_BRPE, pvalue, sub_BRPE


def collect_presses(
    sub_start: int,
    sub_end: int,
    exclude: list,
    timestamp_path: str,
    data_path: str,
    pred_path: str,
    sort: str,
) -> list[list[tuple[str, np.ndarray]]]:
    """
    Collect the word index of every button press for each in-person subject and story, in the prediction error measures' word space.

    Args:
        sub_start (int): The starting subject number.
        sub_end (int): The ending subject number.
        exclude (list): A list of subject numbers to exclude.
        timestamp_path (str): The path to the timestamp files.
        data_path (str): The path to the segmentation data.
        pred_path (str): The path to the prediction error measures of one model size.
        sort (str): Whether the surprise measures are sorted.

    Returns:
        list[list[tuple[str, np.ndarray]]]: For each included subject in order, the (story name, pressed word indices) of their 4 stories.
    """
    get_trial = get_story_index_func(OFFLINE_EXP_ORDER_PATH, OFFLINE_EXP_INDEX_PATH, exp='offline') # type: ignore
    get_name = get_name_func(OFFLINE_EXP_INDEX_PATH)
    order = get_order(OFFLINE_EXP_ORDER_PATH)

    presses = []
    for sub_num in range(sub_start, sub_end + 1):
        if sub_num in exclude:
            continue
        _, df = load_data(data_path, sub_num, sub_num, exp='offline')[0] # type: ignore
        sub_presses = []
        for idx in range(1, 5):
            story_name = get_name(order[sub_num][idx - 1])
            _, gender = get_trial(sub_num, story_name)
            with open(os.path.join(timestamp_path, f"{story_name}_timestamp.pickle"), "rb") as file:
                audio_ts = pickle.load(file)
            with open(os.path.join(pred_path, f"{story_name}_{sort}.pickle"), "rb") as file:
                pred = pickle.load(file)
            (bp_index,) = np.nonzero(find_word_of_BP(df.loc[df["Trial"] == idx, :], audio_ts[gender], idx, -1))
            fix = len(audio_ts[gender].wts['word']) - len(pred.Sur)
            sub_presses.append((story_name, bp_index - fix))
        presses.append(sub_presses)
    return presses


class _BRPENull:
    """
    Fast BRPE for the in-person null test. Reproduces calc_sub_BRPE with ignore=True from pre-collected press indices,
    so the measures can be rolled without reloading the data.
    """
    def __init__(self, presses, pred_path, sort, window, shift) -> None:
        self.window = window
        self.shift = shift
        self.num_subs = len(presses)
        self.offsets = np.arange(-window, window + 1)
        self.stories = sorted({story for sub_presses in presses for story, _ in sub_presses})
        self.data = []
        for story in self.stories:
            with open(os.path.join(pred_path, f"{story}_{sort}.pickle"), "rb") as file:
                pred = pickle.load(file)
            # pred_measures in calc_BRPE: [Sur, Ent[1:], KLD]; Entropy is one word longer
            raw = [np.asarray(pred.Sur, float), np.asarray(pred.Ent, float), np.asarray(pred.KLD, float)]
            num_words = len(raw[0])
            # calc_BRPE divides by every press of the story, including those skipped near the story edges
            count = np.zeros(self.num_subs)
            who, pos = [], []
            for r, sub_presses in enumerate(presses):
                for name, bp in sub_presses:
                    if name != story:
                        continue
                    count[r] = len(bp)
                    for i in bp:
                        if window < i < num_words - window:
                            who.append(r)
                            pos.append(i)
            self.data.append({"raw": raw, "count": count, "who": np.array(who, dtype=int), "pos": np.array(pos, dtype=int)})

    def rows(self, rolls: list[int] | None = None) -> np.ndarray:
        """
        Per-subject BRPE rows, the included subjects' rows of calc_group_BRPE.

        Args:
            rolls (list[int], optional): Circular shift of each story's raw measures, in the order of self.stories. Defaults to no shift.

        Returns:
            np.ndarray: A num_subs x num_pred_measures x (2*window+1) array.
        """
        out = np.zeros((self.num_subs, NUM_PRED_MEASURES, 2 * self.window + 1))
        for s, d in enumerate(self.data):
            roll = 0 if rolls is None else rolls[s]
            measures = [TransientSurprise(np.roll(pv, roll), self.shift) for pv in d["raw"]]
            measures[1] = measures[1][1:]
            heard = d["count"] > 0
            for j, pv in enumerate(measures):
                acc = np.zeros((self.num_subs, 2 * self.window + 1))
                np.add.at(acc, d["who"], pv[d["pos"][:, None] + self.offsets] - np.mean(pv))
                out[heard, j] += acc[heard] / d["count"][heard, None]
        # calc_sub_BRPE averages over each subject's 4 stories
        return out / 4

    def __call__(self, args: tuple[int, int]) -> np.ndarray:
        seed, n = args
        rng = np.random.default_rng(seed)
        draws = np.zeros((n, NUM_PRED_MEASURES, 2 * self.window + 1))
        for i in range(n):
            # One offset per story, shared by all subjects who heard it; at least window words from zero
            rolls = [int(rng.integers(self.window, len(d["raw"][0]) - self.window)) for d in self.data]
            draws[i] = self.rows(rolls=rolls).mean(axis=0)
        return draws


def calc_group_BRPE_null(
    presses: list[list[tuple[str, np.ndarray]]],
    pred_path: str,
    sort: str,
    window: int = 50,
    shift: float = 0.03,
    n_perm: int = 10000,
    max_workers: int = 8,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate the observed in-person subject BRPE and a random null distribution of the group mean (ignore=True).
    Each null draw circularly shifts every story's raw measures by one random offset shared by all subjects who heard it.

    Args:
        presses (list[list[tuple[str, np.ndarray]]]): Pressed word indices from collect_presses.
        pred_path (str): The path to the prediction error measures of one model size.
        sort (str): Whether the surprise measures are sorted.
        window (int, optional): The size of the window in samples. Defaults to 50.
        shift (float, optional): The transient increase shift. Defaults to 0.03.
        n_perm (int, optional): Number of null draws. Defaults to 10000.
        max_workers (int, optional): Number of worker processes. Defaults to 8.
        seed (int, optional): Base random seed. Defaults to 0.

    Returns:
        tuple[np.ndarray, np.ndarray]: The observed num_subs x num_pred_measures x (2*window+1) subject BRPE and the
            n_perm x num_pred_measures x (2*window+1) null distribution of the group mean.
    """
    helper = _BRPENull(presses, pred_path, sort, window, shift)
    observed = helper.rows()

    chunks = [(seed + c, len(a)) for c, a in enumerate(np.array_split(np.arange(n_perm), max_workers * 4))]
    with cf.ProcessPoolExecutor(max_workers=max_workers) as executor:
        null = np.concatenate(list(executor.map(helper, chunks)))

    return observed, null


def maxstat_pvalue(observed: np.ndarray, null: np.ndarray, standardize: bool = False) -> np.ndarray:
    """
    Family-wise error corrected p-values: each position's |BRPE| is compared with the largest |BRPE| over all positions
    in each null draw, separately for each measure.

    Args:
        observed (np.ndarray): A num_pred_measures x (2*window+1) group mean BRPE.
        null (np.ndarray): An n_perm x num_pred_measures x (2*window+1) null distribution.
        standardize (bool, optional): Center and scale each position by the null mean and SD first, for nulls that are
            not centered on zero (e.g. the sentence null). Defaults to False.

    Returns:
        np.ndarray: A num_pred_measures x (2*window+1) array of p-values.
    """
    if standardize:
        mu, sd = null.mean(axis=0), null.std(axis=0)
        observed, null = (observed - mu) / sd, (null - mu) / sd
    max_null = np.abs(null).max(axis=2)
    exceed = (max_null[:, :, None] >= np.abs(observed)[None]).sum(axis=0)
    return (1 + exceed) / (1 + null.shape[0])


def _fill(ax, x, pvalue):
    """
    Fill the area between -1 and 1 on the y-axis where pvalue is less than 0.05.
    """
    ax.fill_between(x, -1, 1, where=(pvalue <= 0.05),facecolor='lightblue',alpha=0.3)
    ax.fill_between(x, -1, 1, where=(pvalue <= 0.01) & (pvalue > 0.001),facecolor='lightblue',alpha=0.3)
    ax.fill_between(x, -1, 1, where=pvalue < 0.001,facecolor='orange',alpha=0.2)

def main(data_path: str, *args, **kwargs):
    sub_start = OFFLINE_SUB_START
    sub_end = OFFLINE_SUB_END
    exclude = OFFLINE_EXP_EXCLUDE

    timestamp_path = TIMESTAMP_PATH
    random_seed_path = OFFLINE_EXP_RANDOM_SEED_PATH
    pred_path = PRED_ERR_RESULTS_PATH
    save_path = 'ButtonPress/plots/BRPE_result'

    model_size = MODEL_SIZE
    sort = MODEL_SORT # Whether the surprise measures are sorted
    window: int = 50 # The number of samples on each side of the button press
    ignore: bool = True # ignore the button press on words with insufficient measures (< window) on the side
    roll: int = 0 # roll distance of the prediction error measures for null test
    tsi_shift: float = 0.03 # shift of the prediction error measures for transient increase calculation
    by_story: bool = False # whether to calculate BRPE by story
    fmt: str = 'pdf' # figure format
    significance: bool = True # whether to plot significance

    if not os.path.isdir(os.path.join(save_path,model_size)): 
        os.mkdir(os.path.join(save_path,model_size))

    start_msg(sub_start, sub_end, exclude, model_size, sort, window, roll, tsi_shift, ignore, by_story,significance)
    time.sleep(4)
    
    BRPE, pvalue, sub_BRPE = calc_group_BRPE(
        sub_start,
        sub_end,
        exclude,
        model_size, 
        timestamp_path, 
        data_path, 
        random_seed_path, 
        os.path.join(pred_path,model_size), 
        sort,
        save_path, 
        window,
        ignore=ignore,
        roll=roll,
        shift=tsi_shift,
        by_story=by_story
    )
    # BRPE = calc_sub_BRPE(14,model_size,timestamp_path,data_path,random_seed_path,pred_path, save_path, window,ignore=ignore, shift=shift)

    legend = PEMs
    if not by_story:
        # Get the "Pastel1" palette from Seaborn
        palette = sns.color_palette("muted")
        # Set the palette as the default color cycle for Matplotlib
        plt.rcParams['axes.prop_cycle'] = plt.cycler(color=palette)
        fig = plt.figure()
        palette = sns.color_palette("muted")
        plt.rcParams['axes.prop_cycle'] = plt.cycler(color=palette)
        x = np.arange(-window, window+1)
        plt.axhline(y=0.0,color='black',linestyle='-',linewidth=1)
        for i in range(BRPE.shape[0]):
            plt.plot(x, BRPE[i,:], label=legend[i])
        plt.legend()
        plt.xlabel('Word Position')
    else:
        get_name = get_name_func(OFFLINE_EXP_INDEX_PATH)
        fig, axes = plt.subplots(1,5,figsize=(20,4))
        for i in range(5):
            x = np.arange(-window, window+1)
            for j in range(NUM_PRED_MEASURES):
                axes[i].plot(x, BRPE[i,j,:], label=legend[j])
            axes[i].legend()
            axes[i].set_xlabel('Position')
            axes[i].set_title(f'{get_name(i)}')


    if not roll and not tsi_shift and not by_story:
        plt.title('Boundary Related Prediction Errors')
        plt.savefig(os.path.join(save_path,model_size,f'average_BRPE_window{window}.{fmt}'))
    elif by_story:
        plt.savefig(os.path.join(save_path,model_size,f'average_BRPE_by_story.{fmt}'))
    elif tsi_shift:
        null_shift_str = f" roll = {roll} " if roll else ""
        tsi_shift_str = f" shift = {tsi_shift} " if tsi_shift else ""
        plt.title(f'Boundary Related Prediction Errors ({null_shift_str}{tsi_shift_str})')
        plt.savefig(os.path.join(save_path,model_size,f'average_BRPE_trans_incr.{fmt}'))
    elif roll:
        plt.title(f'Null Boundary Related Prediction Errors (roll = {roll})')
        plt.savefig(os.path.join(save_path,model_size,f'average_BRPE_null.{fmt}'))
    
    asterisk = [{'*':[],'**':[],'***':[]}] * NUM_PRED_MEASURES
    # asterisk = [
    #     {'*':[-13,4.5,12.5], '***':[1]},
    #     {'*':[-0.5],'***':[3]},
    #     {'*':[-14,1.5,3.5], '***':[2.5]},
    #     {'*':[0], '***':[-13.5,2]},
    #     ]

    
    plot_args = [(BRPE[i,:], PEMs[i]) for i in range(NUM_PRED_MEASURES)]
    
    plot_kwargs = {
        'xarr': np.arange(-window,window+1),
        'figwidth': 6,
        'line0': True,
        'sharey': True,
        'ylim': (-0.05,0.13),
    }
    if not by_story and not roll:
        if not tsi_shift:
            make_subplot(
                'BRPE Result',
                os.path.join(save_path,model_size,f'average_BRPE_indi.{fmt}'),
                *plot_args,
                xarr = np.arange(-window,window+1),
                figwidth=6,
                line0=True
                )
        elif significance:
            make_subplot(
                'BRPE Result normalized',
                os.path.join(save_path,model_size,f'average_BRPE_indi_normalized.{fmt}'),
                *plot_args,
                **plot_kwargs,
                fill=lambda ax,x,i: _fill(ax,x,pvalue[i,:]),
                text=asterisk,
                )
        else:
            make_subplot(
                'BRPE Result normalized',
                os.path.join(save_path,model_size,f'average_BRPE_indi_normalized.{fmt}'),
                *plot_args,
                **plot_kwargs
                )
    elif roll and tsi_shift:
            make_subplot(
                f'BRPE Null Result normalized {roll=}',
                os.path.join(save_path,model_size,f'average_BRPE_indi_null_normalized.{fmt}'),
                *plot_args,
                **plot_kwargs,
                fill=lambda ax,x,i: _fill(ax,x,pvalue[i,:]),
                )



    plt.show()

if __name__ == "__main__":
    data_path = OFFLINE_SEG_DATA_PATH
    main(data_path)