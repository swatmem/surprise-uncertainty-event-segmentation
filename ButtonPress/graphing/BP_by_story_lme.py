import os, sys
import numpy as np
import pandas as pd
from statsmodels.formula.api import mixedlm
import seaborn as sns
import matplotlib.pyplot as plt  # type: ignore

sys.path.append('.')
from ButtonPress.graphing.data_util import *  # type: ignore
from Constants import *


def process_and_analyze_counts(offline_data_path, index_path, order_path, stories, offline_exclude, sub_start, sub_end, normalize=True):
    """
    Process button press counts by story and participant, and fit a linear mixed-effects model.
    
    Returns:
        pd.DataFrame: DataFrame with button press counts, and summary of mixed-effects model.
    """
    offline_data = load_data(offline_data_path, sub_start, sub_end, offline_exclude, exp='offline')
    get_trial = get_story_index_func(order_path, index_path, exp='offline')
    data_records = []

    # Process each story
    for idx, story in enumerate(stories):
        for sub_num, df in offline_data:
            # Get the trial index for this story and participant
            trial, _ = get_trial(sub_num, story)
            # Count button presses for the trial, excluding the first row
            count = df.query(f'Trial == {trial}').shape[0]
            # Only include counts greater than 0
            if normalize:
                count = count / STORY_WORD_COUNTS[story]
            if count > 0:
                data_records.append({"Participant": sub_num, "Story": story, "Story_index": f'{idx}{story}', "Count": count})
    
    # Convert to DataFrame for analysis
    count_df = pd.DataFrame(data_records)

    # Fit a linear mixed-effects model
    model = mixedlm("Count ~ Story_index", count_df, groups=count_df["Participant"])
    lme_results = model.fit()
    print(lme_results.summary())

    plt.figure(figsize=(6, 8))
    sns.boxplot(x="Story", y="Count", data=count_df, palette="muted", showfliers=False)
    plt.scatter(x=count_df["Story"], y=count_df["Count"], color="black", alpha=0.5, marker='.')
    plt.xlabel("Story")
    plt.ylabel("Button Press Count")
    plt.title("Button Press Counts by Story")
    plt.xticks(rotation=30)
    plt.tight_layout()

    return count_df

if __name__ == "__main__":

    index_path = OFFLINE_EXP_INDEX_PATH
    order_path = OFFLINE_EXP_ORDER_PATH
    
    offline_data_path = OFFLINE_SEG_DATA_PATH
    stories = ALL_STORIES
    offline_exclude = OFFLINE_EXP_EXCLUDE
    sub_start = OFFLINE_SUB_START
    sub_end = OFFLINE_SUB_END
    
    process_and_analyze_counts(offline_data_path, index_path, order_path, stories, offline_exclude, sub_start, sub_end, normalize=False)
    process_and_analyze_counts(offline_data_path, index_path, order_path, stories, offline_exclude, sub_start, sub_end)
    plt.show()
    