import os, sys
import matplotlib.pyplot as plt
import pandas as pd

sys.path.append(".")
from Constants import OFFLINE_SEG_DATA_PATH, OFFLINE_SUB_START, OFFLINE_SUB_END, OFFLINE_EXP_EXCLUDE, PLOT_PATH

def BP_by_block(
    sub_start: int,
    sub_end: int,
    exclude: list,
    data_path: str,
    save_path: str,
    show: bool = False,
    fmt: str = "pdf",
    fig_num: int = 0,
) -> None:
    """
    Generate a scatter plot describing the counts of button-press's for each block in one experiment.
    X-axis is the label of blocks and Y-axis is the counts of button-press of each participant.

    Args:
        sub_start (int): The starting subject number included in the analysis.
        sub_end (int): The last subject number included in the analysis.
        exlcude (list): The list storing subject numbers to be excluded in the analysis.
        data_path (str): The path to the experiment result data.
        save_path (str): The path to save the plot.
        show (bool): Whether to display the plot.
        fmt (str): The format of the plot.
    """

    print("Analyzing Button Press by Block...")

    if not os.path.isdir(save_path):
        os.mkdir(save_path)

    # Define data path and list of excluded participants
    data_list = []
    counts = []

    # Loop through the participants and read their CSV files
    for i in range(sub_start, sub_end + 1):
        if i in exclude:
            continue
        # Read the CSV file for the participant
        data = pd.read_csv(
            os.path.join(data_path, f"sub-{i:03}", f"{i:03}_segmentation_data.csv")
        )
        data = data[data["Trial"] != 0]
        # Append participant data to the list
        data_list.append((i, data))
        # Count button press by trials
        trial_counts = data["Trial"].value_counts() - 1
        counts.append((i, trial_counts))

    # Extract trial numbers and counts for all participants
    trial_numbers = [count.index for _, count in counts]
    button_press_counts = [count.values for _, count in counts]

    plt.figure()
    for i, (participant, counts) in enumerate(counts):
        # Sort data by trial numbers
        sorted_data = sorted(
            zip(trial_numbers[i], button_press_counts[i]), key=lambda x: x[0]
        )
        trial_numbers[i], button_press_counts[i] = zip(*sorted_data)
        # Convert trial_numbers to integers and exclude 0
        plt.scatter(
            trial_numbers[i], button_press_counts[i], label=f"Participant {participant}"
        )
        plt.plot(
            trial_numbers[i],
            button_press_counts[i],
            label=f"Participant {participant}",
            linestyle="-",
        )

    # Customize the plot
    plt.xlabel("Block Number")
    plt.ylabel("Button Press Count")
    plt.title("Button Press Counts for Different Blocks by Participants")
    # plt.legend()
    plt.savefig(os.path.join(save_path, f"BP_block.{fmt}"))
    if show:
        plt.show()

    print("done")


if __name__ == "__main__":
    data_path = OFFLINE_SEG_DATA_PATH
    save_path = os.path.join(PLOT_PATH, "BP_counts")
    exclude = OFFLINE_EXP_EXCLUDE
    sub_start = OFFLINE_SUB_START
    sub_end = OFFLINE_SUB_END
    BP_by_block(sub_start, sub_end, exclude, data_path, save_path)
