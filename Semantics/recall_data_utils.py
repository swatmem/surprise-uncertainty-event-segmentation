import os, sys
import re
import json
import pandas as pd

sys.path.append('.')
from Constants import ALL_STORIES, ONLINE_FR_DATA_PATH, ONLINE_FR_EXCLUDE, ONLINE_EXP_VERSIONS

def load_recall_data(result_path: str, story: str, version: str, exclude: list | None=None) -> pd.DataFrame:
    """
    Load recall data from free recall response files in a directory and return a DataFrame.

    Args:
        dir_path (str): The path to the directory containing the CSV files.
        story (str): The name of the story.
        version (str): The version of the story.
        exclude (list | None, optional): A list of participants to exclude from the results. Defaults to None.

    Returns:
        pd.DataFrame: A DataFrame containing the loaded recall data.

    """
    print(f'Loading recall data for {story} {version}...')
    data_path = os.path.join(result_path, 'data')
    all_results = pd.DataFrame([], columns=['story', 'version', 'participant', 'recall'])
    demographic = load_demographic_data(result_path, valid_only=True)
    files = os.listdir(data_path)
    for file in files:
        if file.endswith('.csv') and not file.startswith('.'):
            try:
                tmp = pd.read_csv(os.path.join(data_path, file))
            except pd.errors.EmptyDataError:
                continue
            except:
                import pdb; pdb.set_trace()
            
                raise ValueError

            participant = str(tmp['participant'].item())

            if 'fr_textbox.text' not in tmp.columns:
                if participant in demographic['Participant id'].values:
                    # raise ValueError(f'No recall data found for participant {participant}.')
                    pass
                continue

            recall_rsp = tmp['fr_textbox.text']
            
            if exclude and str(tmp['participant'].item()) in exclude:
                print(f'Participant {participant} excluded.')
                continue
            
            if participant not in demographic['Participant id'].values:
                print(f'Participant {participant} not found in demographic data.')
                # print(recall_rsp)
                continue


            all_results = pd.concat([all_results, pd.DataFrame({'story': story, 'version': version, 'participant': participant, 'recall': recall_rsp})], ignore_index=True)
    # print(all_results)

    if len(all_results['participant']) > len(set(all_results['participant'])):
        duplicate_ids = all_results[all_results.duplicated("participant")]["participant"].values
        print(f'Duplicate participant IDs found: {duplicate_ids}')
        for id in duplicate_ids:
            for i , value in enumerate(all_results.query('participant == @id')['recall'].values):
                print(f'{id}_{i+1}:\n{value}')
    
    if len(all_results['participant']) < len(demographic['Participant id']):
        print('Warning: Missing participants in the recall data.')
        missing_participants = set(demographic['Participant id']) - set(all_results['participant'])
        print(f'Missing participants: {missing_participants}')
    
    if (story != 'Scenario_49') and (len(all_results) != 60): 
        print('WARNING: Incorrect number of participants.')
        input('Press any key to continue...')
    
    return all_results

def load_demographic_data(result_path: str, valid_only: bool=False) -> pd.DataFrame:
    """
    Load demographic data from a CSV file and return a DataFrame.

    Args:
        result_path (str): The path to the directory of the CSV file.
        valid_only (bool, optional): Whether to include only valid participants. Defaults to False.

    Returns:
        pd.DataFrame: A DataFrame containing the loaded demographic data.

    """
    for file in os.listdir(result_path):
        if re.match(r'prolific.*\.csv', file):
            demographic = pd.read_csv(os.path.join(result_path, file))
            break
    else:
        raise FileNotFoundError('No demographic data found.')
    
    if valid_only:
        demographic = demographic.query('Status == "AWAITING REVIEW" | Status == "APPROVED"')
    return demographic

def load_all_recall_data(result_path: str=ONLINE_FR_DATA_PATH, load_version: str | None = None) -> pd.DataFrame:
    """
    Load recall data for all stories and versions.

    Args:
        result_path (str, optional): The path to the directory containing the recall data. Defaults to server address.
        load_version (str | None, optional): The version of the story to load. If None, all versions are loaded. Defaults to None.

    Returns:
        pandas.DataFrame: A DataFrame containing the loaded recall data.
    """
    stories = ALL_STORIES
    if load_version:
        versions = [load_version]
    else:
        versions = ONLINE_EXP_VERSIONS
    exclude = ONLINE_FR_EXCLUDE
    all_results = pd.DataFrame([], columns=['story', 'version', 'participant', 'recall'])
    for story in stories:
        for version in versions:
            path = os.path.join(result_path, story, version)
            result = load_recall_data(path, story, version, exclude[story][version])
            all_results = pd.concat([all_results, result], ignore_index=True)
    return all_results

def load_recall_data_by_story(story: str, result_path: str=ONLINE_FR_DATA_PATH, load_version: str | None = None) -> pd.DataFrame:
    """
    Load recall data for a specific story.

    Args:
        story (str): The name of the story.
        result_path (str, optional): The path to the result directory. Defaults to server.
        load_version (str | None, optional): The version of the story to load. If None, all versions are loaded. Defaults to None.

    Returns:
        pandas.DataFrame: A DataFrame containing the recall data for the specified story.
    """
    if load_version:
        versions = [load_version]
    else:
        versions = ONLINE_EXP_VERSIONS
    exclude = ONLINE_FR_EXCLUDE
    all_results = pd.DataFrame([], columns=['story', 'version', 'participant', 'recall'])
    for version in versions:
        path = os.path.join(result_path, story, version)
        result = load_recall_data(path, story, version, exclude[story][version])
        all_results = pd.concat([all_results, result], ignore_index=True)
    return all_results


if __name__ == "__main__":
    stories = ALL_STORIES
    story = 'Scenario_49'
    version = 'anyorder'
    path = os.path.join(ONLINE_FR_DATA_PATH, story, version)
    exclude = ONLINE_FR_EXCLUDE
    result = load_recall_data(path,story,version, exclude[story][version])
    print(result)
    
    # print(result.query('participant == "652ff86573853b2ae91ad679"')['recall'].values)

    for i, row in result.iterrows():
        l = row['recall']
        length = len(l.split(' '))
        # print(length)
        if length < 50: print('\n', row['participant'], l)
    print()

    # for _, row in result.iterrows():
    #     print(row['participant'])
    #     print(row['recall'])
    #     a = input('Next?')
    #     print()

    # elim = [
    #     '5fc10e3c8200cf0b1b66714c'
    # ]
    # part = result['participant'].values
    # out = list(set(part) - set(elim))
    # for p in out:
    #     print(f'{p},1')
    # print(len(out))
