import os, sys
import pandas as pd
import json

sys.path.append(".")
from Semantics.recall_data_utils import load_recall_data

stories = ['Scenario_49','All_the_Lonely_People', 'Rose_of_the_Evening', 'No_Forwarding_Address', 'Desirees_Baby']
exclude = json.load(open('Experiment/Online_free_recall/exclude_participant.json'))

questionable = json.load(open('Experiment/Online_free_recall/questionable_participants.json'))

output_df = pd.DataFrame(columns=['participant', 'story', 'version', 'response', 'approve', 'bonus'])
for story in stories:
    for version in ['anyorder', 'inorder']:
        if questionable[story][version] == []:
            continue
        
        path = f'/Users/jared/Desktop/Results/{story}/{version}'
        result = load_recall_data(path,story,version, exclude[story][version])

        for pid in questionable[story][version]:
            try:
                response = result.query('participant == @pid')['recall'].values[0]
            except IndexError:
                print(pid)
                import pdb; pdb.set_trace()
            output_df = pd.concat(
                [output_df, pd.DataFrame({
                    'participant': [pid],
                    'story': [story],
                    'version': [version],
                    'response': [response],
                    'approve': [None],
                    'bonus': [None]
                })], ignore_index=True
            )

output_df.to_excel('Experiment/Online_free_recall/questionable_responses.xlsx', index=False)