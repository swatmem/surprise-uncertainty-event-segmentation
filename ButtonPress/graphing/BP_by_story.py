import os, sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from data_util import get_name_func
import scipy.stats as stats

sys.path.append('.')
from Constants import OFFLINE_SEG_DATA_PATH, PLOT_PATH, OFFLINE_EXP_INDEX_PATH, OFFLINE_EXP_ORDER_PATH, STORY_WORD_COUNTS

def BP_by_story(
    sub_start: int,
    sub_end: int,
    exclude: list,
    order_path: str,
    index_path: str,
    data_path: str,
    save_path: str,
    show: bool = False,
    fmt: str = "pdf",
    fig_num: int = 0
) -> None:
    print("Analyzing Button Press by Story...")

    # Read the order of the stories
    order_array = np.array(pd.read_csv(order_path, header=None, delimiter=" "))

    get_name = get_name_func(index_path)

    # Define data path and list of excluded participants
    counts = []
    all_counts = {}  # Dictionary to store counts for each story across all participants
    # Loop through the participants and read their CSV files
    for i in range(sub_start, sub_end + 1):
        if i in exclude:
            continue
        # Read the CSV file for the participant
        data = pd.read_csv(
            os.path.join(data_path, f"sub-{i:03}", f"{i:03}_segmentation_data.csv")
        )
        data = data[data["Trial"] != 0]
        trial_counts = (data["Trial"].value_counts() - 1).sort_index(ascending=True)
       
        trial_counts.index = [
            get_name(order_array[i, trial_number - 1])
            for trial_number in trial_counts.index
        ]
        counts.append((i, trial_counts))
        print(trial_counts[trial_counts > 200])

    # Aggregate counts for box plot
        for story, count in trial_counts.items():
            if story not in all_counts:
                all_counts[story] = []
            all_counts[story].append(count)

    # Create a dictionary to store word counts
    word_counts = STORY_WORD_COUNTS

    # # Normalize counts to percentages
    # for story in all_counts:
    #     all_counts[story] = [count / word_counts[story] for count in all_counts[story]]

    # # Perform ANOVA
    # anova_data = [all_counts[story] for story in sorted(word_counts, key=word_counts.get) if story in all_counts]
    # f_val, p_val = stats.f_oneway(*anova_data)
    # print("ANOVA results: F =", f_val, "P =", p_val)

    # # Plotting
    # sorted_stories = sorted(word_counts, key=word_counts.get)
    # plt.figure(figsize=(8, 8))
    # for i, (participant, count) in enumerate(counts):
    #     sorted_counts = [count[story] / word_counts[story] if story in count else 0 for story in sorted_stories]
    #     plt.scatter(
    #         sorted_stories, sorted_counts, label=f"Participant {participant}", alpha=0.6
    #     )

    # box_plot_data = [all_counts[story] for story in sorted_stories]
    # box = plt.boxplot(box_plot_data, positions=range(len(sorted_stories)), widths=0.35, patch_artist=True)

    # for patch in box['boxes']:
    #     patch.set(facecolor='gray', alpha=0.2)
    #     patch.set_edgecolor('gray')

    # plt.xlabel("Story Name")
    # plt.ylabel("Button Press Percentage (%)")
    # plt.title("Button Press Percentages for Different Stories by Participants")
    # plt.xticks(range(len(sorted_stories)), sorted_stories, rotation=45)
    # plt.tight_layout()
    # plt.savefig(os.path.join(save_path, f"BP_story_normalized.{fmt}"))
    # if show:
    #     plt.show()

    # print("done")



    # Sort the stories by word count
    sorted_stories = sorted(word_counts, key=word_counts.get)

    # Create a scatter plot for each participant
    plt.figure(figsize=(8, 8))  # Adjust the figure size as needed
    for i, (participant, count) in enumerate(counts):
        sorted_counts = [count[story] if story in count else 0 for story in sorted_stories]
        plt.scatter(
            sorted_stories, sorted_counts, label=f"Participant {participant}", alpha=0.6
        )

    # Add a box plot
    box_plot_data = [all_counts[story] for story in sorted_stories]
    box = plt.boxplot(box_plot_data, positions=range(len(sorted_stories)), widths=0.35, patch_artist=True)

    # Customizing the box plot
    for patch in box['boxes']:
        patch.set(facecolor='gray', alpha=0.2)  # Set the fill color and transparency
        patch.set_edgecolor('gray')  # Set the edge color

    # Ensure that all_counts dictionary has list of counts for each story
    anova_data = [all_counts[story] for story in sorted_stories if story in all_counts]
    f_val, p_val = stats.f_oneway(*anova_data)
    print("ANOVA results: F =", f_val, "P =", p_val)

    # Customize the plot
    plt.xlabel("Story Name")
    plt.ylabel("Button Press Count")
    plt.title("Button Press Counts for Different Stories by Participants")
    plt.xticks(range(len(sorted_stories)), sorted_stories, rotation=30)  # Rotate x-axis labels
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, f"BP_story.{fmt}"))
    if show:
        plt.show()

    print("done")

if __name__ == "__main__":
    order_path = OFFLINE_EXP_ORDER_PATH
    index_path = OFFLINE_EXP_INDEX_PATH
    data_path = OFFLINE_SEG_DATA_PATH
    save_path = os.path.join(PLOT_PATH, "BP_counts")
    exclude = [3]
    BP_by_story(1, 40, exclude, order_path, index_path, data_path, save_path)
