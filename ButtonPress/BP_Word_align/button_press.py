import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt  # type: ignore
import scipy.ndimage  # type: ignore
from scipy.special import logit  # type: ignore
import sys
import pickle
import concurrent.futures as cf

sys.path.append(".")
sys.path.append("Prediction_Error")
from ButtonPress.graphing import *  # type: ignore
from Prediction_Error import visualization
from ButtonPress.BP_Word_align.aligned_preprocessing import word_match_story, Word_TS  # type: ignore
from Constants import *

def divide_range(start: float, end: float, n: int) -> list:
    """
    Divides a range between start and end into n sub-ranges of equal size.

    Args:
        start (float): The start of the range.
        end (float): The end of the range.
        n (int): The number of sub-ranges to divide the range into.

    Returns:
        list: A list of tuples representing the sub-ranges. Each tuple contains the start and end of a sub-range.
    """
    range_size = end - start
    part_size = range_size / n
    sub_ranges = [
        (start + i * part_size, start + (i + 1) * part_size) for i in range(n)
    ]
    return sub_ranges


def find_word_of_BP(
    result: pd.DataFrame,
    timestamp: Word_TS,
    story_index: int,
    side_interval: float = -1,
) -> np.ndarray:
    """
    Finds the word of a button press event in a given story.

    Args:
        result (pd.DataFrame): A pandas DataFrame containing the button press events for one subject.
        timestamp (Word_TS): An object containing the timestamps of the words in the story.
        story_index (int): The index of the story in the subject's trial to search for the button press event.
        side_interval (float): If the value is -1, then the output will only mark the current word.
                    Else, the output will mark the words in an interval of specified seconds on either side.
                    Default is -1.

    Returns:
        np.ndarray: An array of zeros and ones indicating whether each word was pressed or not.
    """
    output = np.zeros(timestamp.count)
    df = result.query(f"Trial == {story_index}")
    for id, row in df.iterrows():
        flag = False
        for i in range(timestamp.count):
            a = timestamp.wts["onset"][i]
            b = timestamp.wts["offset"][i]
            c = timestamp.wts["word"][i]
            if (timestamp.wts["onset"][i] <= row["Time"]) and (
                timestamp.wts["offset"][i] >= row["Time"]
            ):
                if side_interval == -1:
                    output[i] = 1
                else:
                    ii, ij = timestamp.find_word_in_interval(
                        side_interval, i, row["Time"]
                    )
                    output[ii : ij + 1] = 1
                flag = True
                break
            if (id == df.index[-1]) and (i == timestamp.count - 1):
                if side_interval == -1:
                    output[i] = 1
                flag = True

        # Raise when press exceeds the last word
        # Some does not match
        if not flag:
            raise ValueError("Button press exceeded all words")
    # plt.plot(output)
    # plt.show()
    return output


def plot_BPP(
    fil_prop: np.ndarray,
    story_name: str,
    smooth_factor: float,
    side_interval: float,
    save_path: str,
    apl_logit: bool = True,
    show: bool = False,
    fmt: str = "png",
):
    """
    Plots the button press proportion for each word in a story.

    Args:
        fil_prop (np.ndarray): Array of button press proportions for each word in the story.
        story_name (str): Name of the story.
        smooth_factor (float): Sigma value for Gaussian smoothing.
        side_interval (float): Interval value for Gaussian smoothing.
        save_path (str): Path to save the plot.
        show (bool, optional): Whether to display the plot. Defaults to False.
    """
    x = np.arange(fil_prop.shape[0])

    fig = plt.figure(figsize=(12, 4))
    plt.plot(x, fil_prop)
    plt.title(
        f'{story_name} (sigma={smooth_factor}{", interval="+f"{2*side_interval:2g}s" if side_interval > 0 else ""})'
    )
    plt.xlabel("Word")
    plt.ylabel("Button Press Proportion")
    if show:
        plt.show()

    if apl_logit:
        fig.savefig(os.path.join(save_path, f"{story_name}_logit.{fmt}"))
    else:
        fig.savefig(os.path.join(save_path, f"{story_name}.{fmt}"))


def ButtonPressProportion(
    story: str,
    all_data: list,
    script_path: str,
    aligner_path: str,
    save_path: str,
    index_path: str,
    order_path: str,
    raw: bool = False,
    save_fmt: str = "png",
    smooth_factor: float = 1,
    side_interval: float = -1,
    parallel: bool = False,
    apl_logit: bool = False,
    exp: str = "offline",
) -> np.ndarray:
    """
    Computes the proportion of button presses for each word in a given script, based on the timestamps of the audio and
    the timestamps of the button presses recorded in CSV files.

    Args:
        script_path (str): Path to the story transcript file.
        aligner_path (str): Path to the aligned word onsets file.
        result_folder (str): Path to the folder containing the CSV files with the button press data.
        save_path (str): Path to the file where the resulting proportion array will be saved.
        save_fmt (str): The format of the file to save the plot. Default is 'png'.
        smooth_factor (float): The smoothing factor (sigma) used for the result array.
                    Default is 1.
        side_interval (float): Correspond to the interval in second one button press covers.
                    If the value is -1, then the output will only mark the current word.
                    Else, the output will mark the words in an interval of specified seconds on either side.
                    Default is -1
        parallel (bool): Whether the function is run in parallel. Default is False.

    Returns:
        np.ndarray: The proportion of button presses for each word in the script, after smoothing with a 1D Gaussian filter.
    """
    if side_interval != -1 and side_interval <= 0:
        raise ValueError("Interval should be positive!")

    get_trial = get_story_index_func(order_path, index_path, exp=exp)

    audio_ts = []
    audio_ts.append(
        word_match_story(script_path, os.path.join(aligner_path, f"Male_{story}_output.txt"))
    )
    audio_ts.append(
        word_match_story(
            script_path, os.path.join(aligner_path, f"Female_{story}_output.txt")
        )
    )
    if audio_ts[0].count != audio_ts[1].count:
        raise Exception("Size does not match.")

    try:
        with open(
            os.path.join(TIMESTAMP_PATH, f"{story}_timestamp.pickle"),
            "wb",
        ) as file:
            pickle.dump(audio_ts, file)
    except:
        print("Timestamp not saved.")

    num_r = 0  # number of participants with this story

    if raw:
        prop = np.zeros((len(all_data), audio_ts[0].count))
        for idx, data in all_data:
            # print(get_trial(idx,story_name))
            trial, gender = get_trial(idx, story)
            if exp != 'online':
                raise ValueError("Raw data is only available for online experiment.")
            prop[num_r] += find_word_of_BP(data, audio_ts[gender], trial, side_interval)
        return prop


    prop = np.zeros(audio_ts[0].count)

    for idx, data in all_data:
        # print(get_trial(idx,story_name))
        trial, gender = get_trial(idx, story)
        if trial > 0 and exp == 'offline':
            # print(data)
            num_r += 1
            prop += find_word_of_BP(data, audio_ts[gender], trial, side_interval)
        elif exp=='online':
            num_r += 1
            prop += find_word_of_BP(data, audio_ts[gender], trial, side_interval)

    # print(prop.sum())


    if num_r > 0:
        prop /= num_r

    # Smooth the button press graph with 1d gaussian filter
    fil_prop = scipy.ndimage.gaussian_filter1d(prop, sigma=smooth_factor)

    if not raw:
        if apl_logit:
            fil_prop = logit(fil_prop)
            np.savetxt(os.path.join(save_path, f"{story}_logit.txt"), fil_prop)
        else:
            np.savetxt(os.path.join(save_path, f"{story}.txt"), fil_prop)

        if not parallel:
            plot_BPP(
                fil_prop,
                story,
                3 / 5,
                1,
                save_path,
                apl_logit=apl_logit,
                show=False,
                fmt=save_fmt,
            )

    return fil_prop


def calc_bpp_offline(
    sub_start: int,
    sub_end: int,
    exclude: list,
    script_path: str,
    aligner_path: str,
    data_path: str,
    save_path: str,
    random_seed_path: str,
    save_fmt: str = "png",
    smooth_factor: float = 1,
    side_interval: float = -1,
    parallel: bool = False,
    apl_logit: bool = False,
    exp: str = "offline",
) -> np.ndarray:
    """
    Calculates the button press proportion from in-person experiment.

    Args:
        sub_start (int): The starting subject index.
        sub_end (int): The ending subject index.
        exclude (list): List of subjects to exclude.
        script_path (str): Path to the script file.
        aligner_path (str): Path to the aligner file.
        data_path (str): Path to the data file.
        save_path (str): Path to save the results.
        random_seed_path (str): Path to the random seed file.
        save_fmt (str, optional): Format to save the results in. Defaults to "png".
        smooth_factor (float, optional): Smoothing factor. Defaults to 1.
        side_interval (float, optional): Side interval. Defaults to -1.
        parallel (bool, optional): Whether to run in parallel. Defaults to False.
        apl_logit (bool, optional): Whether to use apl_logit. Defaults to False.
        exp (str, optional): Experiment type. Defaults to "offline".

    Returns:
        np.ndarray: The calculated button press proportion.
    """
    story_name = os.path.basename(script_path).split("-")[0]
    print(f"----{story_name}----")

    all_data = load_data(data_path, sub_start, sub_end, exclude, exp=exp)

    fil_prop = ButtonPressProportion(
        story_name,
        all_data,
        script_path,
        aligner_path,
        save_path,
        OFFLINE_EXP_INDEX_PATH,
        OFFLINE_EXP_ORDER_PATH,
        save_fmt=save_fmt,
        smooth_factor=smooth_factor,
        side_interval=side_interval,
        parallel=parallel,
        apl_logit=apl_logit,
        exp=exp,
    )

    return fil_prop


def calc_bpp_online(
    story: str,
    exclude: list[str],
    script_path: str,
    aligner_path: str,
    data_path: str,
    save_path: str,
    random_seed_path: str,
    save_fmt: str = "png",
    smooth_factor: float = 1,
    side_interval: float = -1,
    parallel: bool = False,
    apl_logit: bool = False,
    exp: str = "online",
    raw: bool = False
) -> np.ndarray:
    """
    Calculates the button press proportion for an online experiment.

    Args:
        story (str): The name of the story.
        exclude (list[str]): List of subjects to exclude from the analysis.
        script_path (str): The path to the script.
        aligner_path (str): The path to the aligner.
        data_path (str): The path to the data.
        save_path (str): The path to save the results.
        random_seed_path (str): The path to the random seed.
        save_fmt (str, optional): The format to save the results in. Defaults to "png".
        smooth_factor (float, optional): The smoothing factor. Defaults to 1.
        side_interval (float, optional): The side interval. Defaults to -1.
        parallel (bool, optional): Whether to run in parallel. Defaults to False.
        apl_logit (bool, optional): Whether to use apl_logit. Defaults to False.
        exp (str, optional): The type of experiment. Defaults to "online".

    Returns:
        np.ndarray: The calculated button press proportion.
    """
    print(f"----{story}----")

    all_data = load_data(data_path, [story], exclude=exclude, exp=exp, override=True)


    fil_prop = ButtonPressProportion(
        story,
        all_data,
        script_path,
        aligner_path,
        save_path,
        ONLINE_EXP_INDEX_PATH,
        ONLINE_EXP_ORDER_PATH,
        save_fmt=save_fmt,
        smooth_factor=smooth_factor,
        side_interval=side_interval,
        parallel=parallel,
        apl_logit=apl_logit,
        exp=exp,
        raw=raw
    )

    return fil_prop


def parallel_offline(
    sub_start,
    sub_end,
    exclude,
    data_path,
    random_seed_path,
    aligner_folder,
    save_folder,
    script_path,
    apl_logit=False,
):
    # print(os.listdir(script_path))

    futures = dict()
    with cf.ProcessPoolExecutor(max_workers=5) as executor:
        for story in os.listdir(script_path):
            futures[story.split("-")[0]] = executor.submit(
                ButtonPressProportion,
                sub_start,
                sub_end,
                exclude,
                os.path.join(script_path, story),
                os.path.join(aligner_folder),
                data_path,
                save_folder,
                random_seed_path,
                smooth_factor=3 / 5,
                side_interval=1,
                parallel=True,
                apl_logit=apl_logit,
            )
        cf.wait(futures.values())

    for key in futures.keys():
        plot_BPP(
            futures[key].result(),
            key,
            3 / 5,
            1,
            save_folder,
            apl_logit=apl_logit,
            show=False,
            fmt="pdf",
        )


def main(
    data_path,
    aligner_folder,
    script_path,
    save_fmt="pdf",
    smooth_factor=3 / 5,
    side_interval=1,
    apl_logit=False,
    exp: str = "offline",
    raw: bool=False
):
    if exp == 'offline':
        random_seed_path = OFFLINE_EXP_RANDOM_SEED_PATH
        save_folder = OFFLINE_BPP_PATH
        plot_path = os.path.join(PLOT_PATH, "BP&Preds")
        stories = os.listdir(script_path)
        sub_start = OFFLINE_SUB_START
        sub_end = OFFLINE_SUB_END
        exclude = OFFLINE_EXP_EXCLUDE
    elif exp == 'online':
        random_seed_path = ONLINE_EXP_RANDOM_SEED_PATH
        save_folder = ONLINE_BPP_PATH
        plot_path = os.path.join(ONLINE_PLOT_PATH, "BP&Preds")
        stories = ALL_STORIES
        exclude = ONLINE_SEG_EXCLUDE_BY_STORY
        global Data_Override_Cache
        Data_Override_Cache = True # ! Data should be loaded again if data source is changed in any way
    else:
        raise ExpTypeNotSpecifiedError
    
    # print(os.listdir(script_path))
    results = []
    if exp == 'offline':
        for story in stories:
            story_name = story.split("-")[0]
            # ButtonPressProportion(
            #     sub_start,
            #     sub_end,
            #     exclude,
            #     os.path.join(script_path,story),
            #     os.path.join(aligner_folder),
            #     data_path,
            #     save_folder,
            #     random_seed_path,
            #     save_fmt='pdf',
            #     smooth_factor=3/5,
            #     side_interval=1,
            #     apl_logit=apl_logit
            # )
            results.append(
                calc_bpp_offline(
                sub_start,
                sub_end,
                exclude,
                os.path.join(script_path, story),
                os.path.join(aligner_folder),
                data_path,
                save_folder,
                random_seed_path,
                save_fmt=save_fmt,
                smooth_factor=smooth_factor,
                side_interval=side_interval,
                apl_logit=apl_logit,
                exp=exp,
            ))
        visualization.visualize_all(show=False)
    elif exp == 'online':
        if Data_Override_Cache:
            load_data(data_path, stories, exclude=exclude, exp=exp, override=True)
        for story in stories:
             results.append(
                calc_bpp_online(
                story,
                exclude,
                os.path.join(script_path, f'{story}-preprocessed.txt'),
                os.path.join(aligner_folder),
                data_path,
                save_folder,
                random_seed_path,
                save_fmt=save_fmt,
                smooth_factor=smooth_factor,
                side_interval=side_interval,
                apl_logit=apl_logit,
                exp=exp,
                raw=raw
            ))
        if not raw:
            for story in stories:
                visualization.visualize_all(bp_path=save_folder, save_path=plot_path, target_story=story, show=False)

    return zip(stories, results)

def retrieve_raw_BPP_online():
    exp = "online"
    aligner_folder = ALIGNER_PATH
    script_path = TRANSCRIPT_PATH
    smooth_factor = 3 / 5
    side_interval = 3

    BPP = main(
        aligner_folder,
        script_path,
        smooth_factor=smooth_factor,
        side_interval=side_interval,
        exp=exp,
        raw=True,
    )

    return BPP

if __name__ == "__main__":
    exp = "online"
    aligner_folder = ALIGNER_PATH
    script_path = TRANSCRIPT_PATH
    save_fmt = 'pdf'
    apl_logit = False
    smooth_factor = 3 / 5
    side_interval = 3
    
    if exp == 'offline':
        data_path = OFFLINE_SEG_DATA_PATH
    elif exp == 'online':
        # data_path = '/Volumes/ezzyatlab/experiments/GPredicT/Experiment/Online/data'
        data_path = ONLINE_SEG_DATA_PATH
        

    # parallel_main(
    #     sub_start,
    #     sub_end,
    #     exclude,
    #     data_path,
    #     random_seed_path,
    #     aligner_folder,
    #     save_folder,
    #     script_path,
    #     apl_logit
    # )

    main(
        data_path,
        aligner_folder,
        script_path,
        save_fmt,
        smooth_factor,
        side_interval,
        apl_logit,
        exp
    )

