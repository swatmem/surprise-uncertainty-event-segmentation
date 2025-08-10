import numpy as np
import matplotlib.pyplot as plt  # type: ignore
import pandas as pd
import os
import seaborn as sns
import math

from data_util import *  # type: ignore


data_path = "/Volumes/ezzyatlab/experiments/GPredicT/Experiment/Online/data"

exclude_by_story = {
    'Rose_of_the_Evening': ['65c63d2d75830293a68fb72d', '5d2df867d7cc160019673031'],
    'Desirees_Baby': ['6278700097208c3f1b717481'],
    'No_Forwarding_Address': [],
    'All_the_Lonely_People': [],
    'Scenario_49': []
    }

story = 'No_Forwarding_Address'

data = load_data(data_path, [story], exclude=exclude_by_story['Desirees_Baby'], exp='online', override=True)

counts = np.zeros(200)

for i, df in data:
    counts[i] = df.shape[0]
    if df.shape[0] > 500:
        print(i, df.shape[0])

print(counts)

sns.boxplot(counts)
plt.scatter(np.zeros(200), counts)

plt.show()

get_index = get_index_func(index_path)
get_name = get_name_func(index_path)

combined_data = []


for story in stories:
    story_index = get_index(story)
    
    # Online counts
    #online_counts = np.zeros(200)
    for sub_num, df in online_data:
        #online_counts[sub_num] = df.query(f'Trial == {stories.index(story)}').shape[0]
        count = df.query(f'Trial == {stories.index(story)}').shape[0]
        if count > 0:  # Only include if there's data
            combined_data.append({'Story': story, 'Count': count, 'Type': 'Online'})

    
    #print(online_counts)
    # In-person counts
    offline_counts = np.zeros(len(offline_data))
    #for i, (sub_num, df) in enumerate(offline_data):
    for sub_num, df in offline_data:
        trial = get_trial(sub_num, story)
        #offline_counts[i] = df.query(f'Trial == {trial}').shape[0]
        count = df.query(f'Trial == {trial}').shape[0]
        if count > 0:  # Only include if there's data
            combined_data.append({'Story': story, 'Count': count, 'Type': 'In-person'})

    # offline_counts = offline_counts[np.nonzero(offline_counts)]
    
    # offline_series = pd.Series(offline_counts, name='In-person')
    # online_series = pd.Series(online_counts, name='Online')

combined_df = pd.DataFrame(combined_data)
word_counts = {'Desirees_Baby': 2154, 'Rose_of_the_Evening': 2684, 'Scenario_49': 1605, 'All_the_Lonely_People': 2318, 'No_Forwarding_Address': 2141}
combined_df['WordCount'] = combined_df['Story'].map(word_counts)

combined_df.sort_values('WordCount', inplace=True)

plt.figure(figsize=(10, 6))
sns.boxplot(x='Story', y='Count', hue='Type', data=combined_df, order=sorted(stories, key=lambda x: word_counts[x]))
sns.stripplot(x='Story', y='Count', hue='Type', data=combined_df, order=sorted(stories, key=lambda x: word_counts[x]), dodge=True, alpha=0.4)
plt.title('Online vs In-person Counts by Story')
plt.xticks(rotation=45)
plt.legend(title='Type')
plt.savefig(os.path.join(plot_save_path, 'Combined_Comp.png'))
plt.show()

    
    
#     comb_result = pd.concat([offline_series, online_series], axis=1)
    
#     plt.figure()
#     sns.boxplot(comb_result)
#     plt.title(story)
    
#     plt.savefig(os.path.join(plot_save_path, f'Comp_{story}.png'))
    

# plt.show()
