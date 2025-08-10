
import os, sys
import numpy as np
import matplotlib.pyplot as plt  # type: ignore
import pandas as pd
import seaborn as sns
from scipy import stats

sys.path.append('.')
from ButtonPress.graphing.data_util import *  # type: ignore
from Constants import *


def online_offline_comparison(online_data_path, offline_data_path, plot_save_path, index_path, order_path, stories, online_exclude, offline_exclude, sub_start, sub_end):
    get_trial = get_story_index_func(order_path, index_path, exp='offline')
    online_data = load_data(online_data_path, stories, online_exclude, exp='online')
    offline_data = load_data(offline_data_path, sub_start, sub_end, offline_exclude, exp='offline')

    for story in stories:
        
        # Online counts
        online_counts = np.zeros(200)
        for sub_num, df in online_data:
            online_counts[sub_num] = df.query(f'Trial == {stories.index(story)}').shape[0]
        
        # In-person counts
        offline_counts = np.zeros(len(offline_data))
        for i, (sub_num, df) in enumerate(offline_data):
            trial, _ = get_trial(sub_num, story)
            offline_counts[i] = df.query(f'Trial == {trial}').shape[0]
        offline_counts = offline_counts[np.nonzero(offline_counts)]
        
        offline_series = pd.Series(offline_counts, name='In-person')
        online_series = pd.Series(online_counts, name='Online')
        
        comb_result = pd.concat([offline_series, online_series], axis=1)
        
        plt.figure()
        sns.boxplot(data=comb_result, palette = 'Set2')
        sns.stripplot(data=comb_result, alpha=0.5, palette = 'Set2')
        plt.title(story)
        
        plt.savefig(os.path.join(plot_save_path, f'Comp_{story}.png'))
    plt.show()
    
def ttest_all_stories(data: list[list[int]]):
    result = np.zeros((len(data),len(data)))
    for i in range(len(data)):
        for j in range(len(data)):
            result[i, j] = stats.ttest_ind(data[i], data[j], equal_var=False).pvalue
    return result

def all_comparison(online_data_path, offline_data_path, plot_save_path, index_path, order_path, stories, online_exclude, offline_exclude, sub_start, sub_end, word_counts, normalize=False):
    get_trial = get_story_index_func(order_path, index_path, exp='offline')
    online_data = load_data(online_data_path, stories, online_exclude, exp='online')
    offline_data = load_data(offline_data_path, sub_start, sub_end, offline_exclude, exp='offline')

    combined_data = []
    
    t_test_results = {}

    all_offline = []
    all_online = []
    calc_online = []
    for story in stories:
        # In-person counts
        offline_counts = []
        for sub_num, df in offline_data:
            trial, _ = get_trial(sub_num, story)
            count = df.query(f'Trial == {trial}').shape[0]
            if count > 200:
                print(count)
            if count > 0 and count < 800:  # Only include if there's data
                if normalize:
                    count = count / word_counts[story]
                combined_data.append({'Story': story, 'Count': count, 'Type': 'In-person'})
            offline_counts.append(count)
        all_offline.append(offline_counts)

        # Online counts
        online_counts = []
        for sub_num, df in online_data:
            count = df.query(f'Trial == {stories.index(story)}').shape[0]
            if count > 0 and count < 800:  # Only include if there's data
                if normalize:
                    count = count / word_counts[story]
                combined_data.append({'Story': story, 'Count': count, 'Type': 'Online'})
            online_counts.append(count)
        all_online.append(online_counts)
        calc_online.extend(online_counts)
  
        # Perform Welch's t-test (does not assume equal population variance)
        t_stat, p_value = stats.ttest_ind(online_counts, offline_counts, equal_var=False)
        t_test_results[story] = p_value
    
    mean_value = np.mean(calc_online)
    print(f'mean_value',mean_value)
    std_dev = np.std(calc_online, ddof=1)
    print(std_dev)
    n = len(calc_online)
    print(n)
    
    print(t_test_results)
    print('!!!')
    print(ttest_all_stories(all_offline))
    print(ttest_all_stories(all_online))
    combined_df = pd.DataFrame(combined_data)
    # Sorting stories by word count
    combined_df['WordCount'] = combined_df['Story'].map(word_counts)
    combined_df.sort_values('WordCount', inplace=True)
    
    # combined_df['StoryType'] = combined_df['Story'] + ' (' + combined_df['Type'] + ')'
    # story_types = combined_df['StoryType'].unique()
    # palette = sns.color_palette("Paired", len(story_types))
    # color_map = dict(zip(story_types, palette))

    plt.figure(figsize=(8,9))
    sns.boxplot(x='Story', y='Count', hue='Type', data=combined_df, order=sorted(stories, key=lambda x: word_counts[x]), palette='muted')
    #sns.stripplot(x='Story', y='Count', hue='Type', data=combined_df, order=sorted(stories, key=lambda x: word_counts[x]), dodge=True, alpha=0.3)

    # Annotating significant t-test results
    for i, story in enumerate(sorted(stories, key=lambda x: word_counts[x])):
        print(story, t_test_results[story])
        if t_test_results[story] < 0.05:
            plt.text(i, combined_df['Count'].max() * 0.9, '*', ha='center', va='bottom',fontsize=14)

    plt.xticks(rotation=20)
    plt.legend(title='Type')
    # plt.ylim(0, 450)
    if normalize:
        plt.title('Online vs In-person Button Press Percentage by Story')
        plt.ylabel('Button Press Percentage (%)')
    else:
        plt.title('Online vs In-person Button Press Count by Story')
        plt.ylabel('Button Press Count')
    
    if normalize:
        plt.savefig(os.path.join(plot_save_path, 'Combined_Comp_Norm.pdf'))
    else:
        plt.savefig(os.path.join(plot_save_path, 'Combined_Comp.pdf'))
   # plt.show()

if __name__ == "__main__":
    plot_save_path = os.path.join(PLOT_PATH, 'BP_comparison')
    index_path = OFFLINE_EXP_INDEX_PATH
    order_path = OFFLINE_EXP_ORDER_PATH
    
    online_data_path = ONLINE_SEG_DATA_PATH
    offline_data_path = OFFLINE_SEG_DATA_PATH
    stories = ALL_STORIES
    online_exclude = ONLINE_SEG_EXCLUDE_BY_STORY
    offline_exclude = OFFLINE_EXP_EXCLUDE
    sub_start = OFFLINE_SUB_START
    sub_end = OFFLINE_SUB_END
    
    word_counts = {'Desirees_Baby': 2154, 'Rose_of_the_Evening': 2684, 'Scenario_49': 1605, 'All_the_Lonely_People': 2318, 'No_Forwarding_Address': 2141}
    
    #online_offline_comparison(online_data_path, offline_data_path, plot_save_path, index_path, order_path, stories, online_exclude, offline_exclude, sub_start, sub_end)
    all_comparison(online_data_path, offline_data_path, plot_save_path, index_path, order_path, stories, online_exclude, offline_exclude, sub_start, sub_end, word_counts)
    all_comparison(online_data_path, offline_data_path, plot_save_path, index_path, order_path, stories, online_exclude, offline_exclude, sub_start, sub_end, word_counts, normalize=True)
    plt.show()