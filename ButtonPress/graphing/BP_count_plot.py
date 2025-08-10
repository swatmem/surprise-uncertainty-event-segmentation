
import os, sys
import numpy as np
import matplotlib.pyplot as plt  # type: ignore
import pandas as pd
import seaborn as sns
from scipy import stats

sys.path.append('.')
from ButtonPress.graphing.data_util import *  # type: ignore
from Constants import *


# Function to prepare counts for plot, adapted from all_comparison's counting logic
def prepare_counts_for_plot(offline_data_path, order_path, index_path, stories, offline_exclude, sub_start, sub_end):
    get_trial = get_story_index_func(order_path, index_path, exp='offline')
    offline_data = load_data(offline_data_path, sub_start, sub_end, offline_exclude, exp='offline')
    
    all_counts = {}  # Dictionary to store counts for each story across all participants
    counts = []  # List to store counts for each participant for scatter plot

    for story in stories:
        offline_counts = []
        for sub_num, df in offline_data:
            trial = get_trial(sub_num, story)
            # Exclude the first row for each `Trial == trial`
            count = df.query(f'Trial == {trial}').iloc[1:].shape[0]
            
            if count > 200:
                print(count)  # Print if count exceeds 200
                
            # Append count data for plotting
            if count > 0:
                offline_counts.append(count)
                
                # Add counts per participant for box plot
                if story not in all_counts:
                    all_counts[story] = []
                all_counts[story].append(count)

        counts.append((story, offline_counts))

    return counts, all_counts

if __name__ == "__main__":
    # Define paths and parameters
    plot_save_path = os.path.join(PLOT_PATH, 'BP_comparison')
    index_path = OFFLINE_EXP_INDEX_PATH
    order_path = OFFLINE_EXP_ORDER_PATH
    
    offline_data_path = OFFLINE_SEG_DATA_PATH
    stories = ALL_STORIES
    offline_exclude = OFFLINE_EXP_EXCLUDE
    sub_start = OFFLINE_SUB_START
    sub_end = OFFLINE_SUB_END
    
    word_counts = {
        'Desirees_Baby': 2154, 
        'Rose_of_the_Evening': 2684, 
        'Scenario_49': 1605, 
        'All_the_Lonely_People': 2318, 
        'No_Forwarding_Address': 2141
    }

    # Prepare counts data
    counts, all_counts = prepare_counts_for_plot(offline_data_path, order_path, index_path, stories, offline_exclude, sub_start, sub_end)

    # Sorted list of stories for consistent order
    sorted_stories = sorted(stories, key=lambda story: word_counts.get(story, 0))  # Sort by word count if provided

    # Plotting the scatter and box plot
    plt.figure(figsize=(10, 8))

    # Scatter plot for each participant's count per story
    for story, offline_counts in counts:
        sorted_counts = [offline_counts[sorted_stories.index(story)] if story in sorted_stories else 0 for story in sorted_stories]
        plt.scatter(sorted_stories, sorted_counts, label=f"{story}", alpha=0.6)

    # Box plot
    box_plot_data = [all_counts[story] for story in sorted_stories if story in all_counts]
    box = plt.boxplot(box_plot_data, positions=range(len(sorted_stories)), widths=0.35, patch_artist=True)

    # Customize box plot appearance
    for patch in box['boxes']:
        patch.set(facecolor='gray', alpha=0.2)  # Set box color and transparency
        patch.set_edgecolor('gray')

    # Perform ANOVA
    anova_data = [all_counts[story] for story in sorted_stories if story in all_counts]
    f_val, p_val = stats.f_oneway(*anova_data)
    print("ANOVA results: F =", f_val, "P =", p_val)

    # Customize plot labels and title
    plt.xlabel("Story Name")
    plt.ylabel("Button Press Count")
    plt.title("Button Press Counts for Different Stories by Participants")
    plt.xticks(range(len(sorted_stories)), sorted_stories, rotation=30)
    plt.tight_layout()

    # Save and show the plot
    if not os.path.exists(plot_save_path):
        os.makedirs(plot_save_path)
        
    plt.show()
