import os, sys
import numpy as np
import pandas as pd
import math
import matplotlib.pyplot as plt #type: ignore
import numpy as np
import pandas as pd
import math
import pickle

sys.path.append('.')
from Prediction_Error.CalcPredMeasures import PredMeasure

# plt.rcParams['text.usetex'] = True
fig = 1


def to_wave(arr: np.ndarray) -> np.ndarray:
    """
    Converts an array of amplitudes to a waveform by taking the cumulative sum of the amplitudes.

    Args:
        arr (np.ndarray): An array of amplitudes.

    Returns:
        np.ndarray: An array representing the waveform.
    """
    avg = np.average(arr)
    adj = np.ones(arr.shape[0]) * avg
    arr -= adj
    wav = np.zeros(arr.shape[0])
    wav[0] = arr[0]
    for i, amp in enumerate(arr):
        if i == 0:
            continue
        wav[i] = amp + wav[i - 1]
    return wav


def smooth_curve(arr: np.ndarray, win: int) -> np.ndarray:
    """
    Smooths a given array using a moving average window of given size.

    Args:
        arr (np.ndarray): The input array to be smoothed.
        win (int): The size of the moving average window.

    Returns:
        np.ndarray: The smoothed array.
    """
    output = []
    for i in range(win, arr.shape[0]):
        p = 0.0
        for j in range(i - win, i):
            p += arr[j]
        p /= win
        output.append(p)
    return np.array(output)


def plot(arr: np.ndarray, story_name: str, measure: str | None = None) -> None:
    """
    Plots a numpy array.

    Args:
        arr (np.ndarray): The numpy array to plot.
        story_name (str): The name of the story.
        measure (str): The prediction error measure to be plotted. Default is None.
    """
    global fig
    plt.figure(fig)
    x = np.arange(arr.shape[0])
    plt.plot(x, arr)
    plt.xlabel("Word")
    if measure:
        plt.title(f"{story_name} ({measure})")
        plt.ylabel(measure)
    else:
        plt.title(story_name)
    fig += 1


def make_subplot(
    story_name: str,
    save_path: str | None = None,
    *args: tuple[np.ndarray, str],
    **kwargs,
):
    """
    Creates a subplot with multiple plots for each input array.

    Args:
        story_name (str): The title of the subplot.
        *args (tuple): A variable number of tuples containing a numpy array and a string label of the prediction error measure.

    Returns:
        plt.figure: The created figure.
    """
    if "sharey" not in kwargs.keys():
        sharey = False
    else:
        sharey = kwargs["sharey"]
    if "figwidth" in kwargs.keys():
        figwidth = kwargs["figwidth"]
    else:
        figwidth = 8
    fig, axs = plt.subplots(
        len(args), 1, figsize=(figwidth, len(args) * 3), sharex=True, sharey=sharey
    )
    plt.subplots_adjust(hspace=0.5)
    for i, (pv, measure) in enumerate(args):
        if "line0" in kwargs.keys() and kwargs["line0"]:
            axs[i].axhline(y=0, color="black", linestyle="-", linewidth=1)
        if "xarr" in kwargs.keys():
            axs[i].plot(kwargs["xarr"], pv)
        else:
            axs[i].plot(pv)
        axs[i].set_title(measure)
        axs[i].set_xlabel("Word")
        axs[i].set_ylabel(measure)
        if "fill" in kwargs.keys() and "xarr" in kwargs.keys():
            kwargs["fill"](axs[i], kwargs["xarr"], i)
        if "text" in kwargs.keys():
            for sig in kwargs["text"][i].keys():
                for loc in kwargs["text"][i][sig]:
                    axs[i].text(loc, 0.028, sig, ha="center", va="center")
    fig.suptitle(story_name, fontsize=16)
    if "ylim" in kwargs.keys() and sharey:
        axs[0].set_ylim(kwargs["ylim"])

    if save_path:
        fig.savefig(save_path)
    return fig


def visualize_all(
    bp_path: str = "ButtonPress/plots/ButtonPressProportion",
    save_path: str = "ButtonPress/plots/BP&Preds",
    model_size="gpt2-xl",
    target_story=None,
    sort="unsorted",
    show=False,
):
    """
    Visualizes all prediction error measures for a given model size and story.

    Args:
        model_size (str): The size of the GPT-2 model to use. Default is "gpt2-xl".
        target_story (str): The name of the story to visualize. If None, visualizes all stories.
        sort (str): The sorting method to use for the prediction error measures. Default is "unsorted".
        show (bool): Whether to display the plot. Default is False.

    Returns:
        None
    """
    # target_story = "All_the_Lonely_People"

    print("\nVisualization of all prediction error measures")

    pred_path = "Prediction_Error/PredMeasureResults"
    index_path = "Experiment/In_person/random_seed/5story_4stimulus_index.csv"

    if not os.path.isdir(os.path.join(save_path, model_size)):
        os.makedirs(os.path.join(save_path, model_size))

    stories = pd.read_csv(index_path)

    for story_name in stories["Story"]:
        if target_story and story_name != target_story:
            continue

        print(story_name)

        # Load the measures for the story name
        with open(
            os.path.join(pred_path, model_size, f"{story_name}_{sort}.pickle"), "rb"
        ) as f:
            S = pickle.load(f)

        BP = np.loadtxt(os.path.join(bp_path, f"{story_name}.txt"))

        fig = make_subplot(
            story_name,
            os.path.join(save_path, model_size, f"{story_name}_{sort}.pdf"),
            (BP[1:], "Button Press Proportion"),
            (S.Sur, "Surprisal"),
            (S.Ent[1:], "Entropy"),
            (S.CE, "Cross Entropy"),
            (S.KLD, "KL Divergence"),
        )

        if show:
            plt.show()


if __name__ == "__main__":
    visualize_all()
