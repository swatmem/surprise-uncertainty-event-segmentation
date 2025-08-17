import os, sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from scipy.stats import f_oneway

sys.path.append('.')
from ButtonPress.graphing.data_util import *  # type: ignore
from Constants import OFFLINE_SEG_DATA_PATH, OFFLINE_SUB_START, OFFLINE_SUB_END, OFFLINE_EXP_EXCLUDE, PLOT_PATH

def BP_by_block(
    sub_start: int,
    sub_end: int,
    exclude: list,
    data_path: str,
    save_path: str,
    show: bool = True,
    fmt: str = "pdf",
    fig_num: int = 0,
) -> pd.DataFrame:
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

    all_data = pd.DataFrame()
    
    # Read and concatenate data for each participant
    for i in range(sub_start, sub_end + 1):
        if i in exclude:
            continue
        try:
            data = pd.read_csv(os.path.join(data_path, f"sub-{i:03}", f"{i:03}_segmentation_data.csv"))
            data = data[data["Trial"] != 0]
            data['Participant'] = i
            all_data = pd.concat([all_data, data])
        except FileNotFoundError:
            print(f"Data for subject {i} not found.")
            continue

    # Group by trial and participant and count button presses
    grouped_data = all_data.groupby(['Participant', 'Trial']).size().reset_index(name='Count')

    global_mean = grouped_data['Count'].mean()
    global_std = grouped_data['Count'].std()

    # Normalize the counts
    #grouped_data['Normalized Count'] = grouped_data.groupby('Participant')['Count'].transform(
       # lambda x: (x - x.mean()) / x.std())
    grouped_data['Normalized Count'] = grouped_data['Count'].apply(lambda x: (x - global_mean) / global_std)

    # Prepare data for ANOVA
    anova_data = [grouped_data[grouped_data['Trial'] == trial]['Normalized Count'] for trial in sorted(grouped_data['Trial'].unique())]
    f_val, p_val = f_oneway(*anova_data)
    print(f"ANOVA results: F = {f_val}, P = {p_val}")

    plt.figure(figsize=(6,8))
    
    # Create box plot with customized colors
    box_data = [grouped_data[grouped_data['Trial'] == trial]['Normalized Count'] for trial in grouped_data['Trial'].unique()]
    boxplot_elements = plt.boxplot(box_data, positions=grouped_data['Trial'].unique(), widths=0.6, patch_artist=True)

    # Customize the box plot appearance
    for box in boxplot_elements['boxes']:
        # Set edge color
        box.set(color='lightgrey', alpha=0.5)
        # Set fill color
        box.set_facecolor('lightgrey')

    # Overlay scatter plot
    for participant in grouped_data['Participant'].unique():
        participant_data = grouped_data[grouped_data['Participant'] == participant]
        plt.scatter(participant_data['Trial'], participant_data['Normalized Count'], label=f"Participant {participant}")
        plt.plot(participant_data['Trial'], participant_data['Normalized Count'], alpha=0.2)

    plt.xlabel("Block Number")
    plt.ylabel("Button Press Count")
    plt.title("Button Press Counts for Different Blocks by Participants")
    plt.savefig(os.path.join(save_path, f"BP_block.{fmt}"))
    if show:
        plt.show()

    print("done")
    return grouped_data

def test_block(data: pd.DataFrame):
    all_trial = np.zeros((4,data.shape[0]//4))
    for i in range(1,5):
        all_trial[i-1,:] = data.query(f'Trial == {i}')['Count'].to_numpy()
    
    result = np.zeros((4,4))
    for i in range(4):
        for j in range(4):
            print(ttest_ind(all_trial[i], all_trial[j]))
            result[i, j] = ttest_ind(all_trial[i], all_trial[j]).pvalue
    print(result)
    


if __name__ == "__main__":
    data_path = OFFLINE_SEG_DATA_PATH
    save_path = os.path.join(PLOT_PATH, "BP_counts")
    sub_start = OFFLINE_SUB_START
    sub_end = OFFLINE_SUB_END
    exclude = OFFLINE_EXP_EXCLUDE
    data = BP_by_block(sub_start, sub_end, exclude, data_path, save_path, show=False)
    test_block(data)