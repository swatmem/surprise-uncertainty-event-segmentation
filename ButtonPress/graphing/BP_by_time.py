# %%
import os, sys
import numpy as np
import matplotlib.pyplot as plt  # type: ignore
import pandas as pd
import pdb
import seaborn as sns
from data_util import *  # type: ignore

sys.path.append('.')
from Constants import *

def plot_by_time(
    output: dict[int, list],
    save_path: str,
    fig_num: int = 0,
    fmt: str = "png",
    show: bool = False,
):
    """
    Plot button press by time points

    Args:
        output (dict[int, list]): Output to be displayed
        save_path (str): Path where the plots will be stored
        fig_num (int, optional): The starting figure number. Defaults to 0.
        fmt (str, optional): The format of the saved PNG plots. Defaults to 'png'.
        show (bool, optional): Whether to display the plots. Defaults to False.
    """
    get_name = get_name_func(index_path)  # type: ignore
    
    # Get the "Pastel1" palette from Seaborn
    palette = sns.color_palette("Paired")
    # Set the palette as the default color cycle for Matplotlib
    plt.rcParams['axes.prop_cycle'] = plt.cycler(color=palette)
    
    for idx, story_index in enumerate(output.keys()):
        plt.figure(idx + fig_num, figsize= (8,10))
        for x, y in output[story_index]:
            plt.plot(x, y, ".")
            plt.title(get_name(story_index))
            plt.ylim([0, len(output[story_index]) + 1])
            plt.xlabel("Time (s)")
            plt.ylabel("Participant Number")
            plt.savefig(os.path.join(save_path, f"{get_name(story_index)}.{fmt}"))

    if show:
        plt.show()


def BP_by_time_online(
    data_path: str,
    stories: list[str],
    exclude: list[str],
    save_path: str,
    random_seed_path: str,
    fig_num: int = 0,
    exp: str = "online",
    fmt: str = "png",
    show: bool = False,
):
    """
    Plots button press data by time for each participant from online experiment and saves the plots as PNG files.

    Args:
        data_path (str): The path to the button press data file.
        stories (list[str]): All stories to be displayed
        exclude (list[str]): A list of participant id to exclude.
        save_path (str): The path to the directory where the PNG files will be saved.
        random_seed_path (str): Story and experiment related files path
        fig_num (int, optional): The starting figure number. Defaults to 0.
        show (bool, optional): Whether to display the plots. Defaults to False.
        fmt (str, optional): The format of the saved PNG plots. Defaults to 'png'.
        exp (str): The experiment type. Needs to be 'online'
    """
    get_index = get_index_func(os.path.join(random_seed_path, "5story_4stimulus_index.csv"))  # type: ignore

    output: dict[int, list] = dict()

    for story in stories:
        story_index = get_index(story)

        all_data = load_data(data_path, [story], exclude=exclude, exp=exp)  # type: ignore

        for idx, data in all_data:
            time = data["Time"][1:].to_numpy()
            time_y = np.ones(time.shape) * idx
            if story_index in output.keys():
                output[story_index].append((time, time_y))
            else:
                output[story_index] = [(time, time_y)]

    if not os.path.isdir(save_path):
        os.mkdir(save_path)

    plot_by_time(output, save_path, fig_num, fmt, show)

    print("done")


def BP_by_time(
    sub_start: int,
    sub_end: int,
    exclude: list,
    data_path: str,
    save_path: str,
    order_path: str,
    index_path: str,
    show: bool = False,
    fmt: str = "png",
    fig_num: int = 0,
    exp: str = "offline",
) -> None:
    """
    Plots button press data by time for each participant and saves the plots as PNG files.

    Args:
        sub_start (int): The starting participant number.
        sub_end (int): The ending participant number.
        exclude (list): A list of participant numbers to exclude.
        data_path (str): The path to the button press data file.
        save_path (str): The path to the directory where the PNG files will be saved.
        order_path (str): The path to the file containing the order of the stories.
        index_path (str): The path to the file containing the index of the stories.
        show (bool, optional): Whether to display the plots. Defaults to False.
        fmt (str, optional): The format of the saved PNG plots. Defaults to 'png'.
        fig_num (int, optional): The starting figure number. Defaults to 0.
    """
    print("Analyzing Button Press by Time...")

    all_data = load_data(data_path, sub_start, sub_end, exclude, exp=exp)  # type: ignore

    order = get_order(order_path)  # type: ignore

    # Generate x and y values for the graph
    output: dict[int, list] = dict()

    for idx, data in all_data:
        for t in range(1, 5):
            story_name = order[idx, t - 1]
            time = data.loc[data["Trial"] == t, "Time"][1:].to_numpy()
            time_y = np.ones(time.shape) * idx
            if story_name in output.keys():
                output[story_name].append((time, time_y))
            else:
                output[story_name] = [(time, time_y)]
    # output

    if not os.path.isdir(save_path):
        os.mkdir(save_path)

    plot_by_time(output, save_path, fig_num, fmt, show)

    print("done")


if __name__ == "__main__":
    exp = "offline"
    index_path = OFFLINE_EXP_INDEX_PATH
    order_path = OFFLINE_EXP_ORDER_PATH

    if exp == "offline":
        data_path = OFFLINE_SEG_DATA_PATH
        save_path = os.path.join(PLOT_PATH, "BP_T")

        sub_start = OFFLINE_SUB_START
        sub_end = OFFLINE_SUB_END
        exclude_str = OFFLINE_EXP_EXCLUDE

        BP_by_time(
            sub_start,
            sub_end,
            exclude_str,
            data_path,
            save_path,
            order_path,
            index_path,
            show=False,
            exp=exp,
        )

    elif exp == "online":
        data_path = ONLINE_SEG_DATA_PATH
        save_path = os.path.join(ONLINE_PLOT_PATH, "BP_T")
        random_seed_path = ONLINE_EXP_RANDOM_SEED_PATH

        stories = ALL_STORIES
        exclude = ONLINE_SEG_EXCLUDE_BY_STORY # type: ignore

        BP_by_time_online(data_path, stories, exclude, save_path, random_seed_path, exp=exp, show=True) #type: ignore
    else:
        raise InvalidExpTypeError  # type: ignore
