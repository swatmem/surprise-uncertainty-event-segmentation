import os, sys
import numpy as np
import pandas as pd
import gzip
from typing import Callable
import pickle

sys.path.append('.')
from Constants import (
    OFFLINE_EXP_ORDER_PATH, 
    ONLINE_EXP_ORDER_PATH, 
    ONLINE_SEG_EXCLUDE_BY_STORY, 
    ONLINE_SEG_NULL_EXCLUDE_BY_STORY,
    OFFLINE_EXP_INDEX_PATH,
    ONLINE_SEG_DATA_PATH,
    OFFLINE_SEG_DATA_PATH,
    ALL_STORIES,
    ONLINE_EXP_RANDOM_SEED_PATH,
    ONLINE_NUM_SUB
)

class ExpTypeNotSpecifiedError(Exception):
    """Raised when the experiment type is not specified."""
    def __init__(self, message="Experiment type not specified."):
        self.message = message
        super().__init__(self.message)

class InvalidExpTypeError(Exception):
    """Raised when the experiment type is invalid."""
    def __init__(self, message="Invalid experiment type."):
        self.message = message
        super().__init__(self.message)

class StoryNotFound(Exception):
    """Raised when a story is not found"""
    def __init__(self, story: str):
        super().__init__(f"Story not found: {story}")

class StoryIndexNotFound(Exception):
    """Raised when a story index is not found"""
    def __init__(self, index: int):
        super().__init__(f"Story index not found: {index}")

def encode_cache_name(stories: list[str]) -> str:
    """
    Encode the story names into a string for the cache file name.

    Args:
        stories (list[str]): A list of story names.

    Returns:
        str: The encoded cache file name.
    """
    return f"{len(stories)}{''.join([story[0].lower() for story in stories])}.pickle"

def load_data(path, *args, **kwargs) -> list[tuple[int, pd.DataFrame]]:
    """
    Load data based on the experiment type.

    If the experiment is offline, the function calls `load_data_offline`.

    Args:
        path (str): The path to the directory containing the subject data.
        sub_start (int): The index of the first subject to load.
        sub_end (int): The index of the last subject to load.
        exclude (list, optional): A list of subject indices to exclude from the loaded data. Defaults to [].

    Returns:
        list[tuple[int, pd.DataFrame]]: A list of tuples, where each tuple contains a subject number and a pandas DataFrame of the loaded data.

    
    If the experiment is online, the function calls `load_data_online`.

    Args:
        path (str): The path to the directory containing the data.
        story (str): The story name to be analyzed.
        exclude (dict, optional): A dictionary of story names and a list of files to exclude from loading. Defaults to {}.
        override (bool, optional): Whether to override the cache and load new data. Defaults to False.

    Returns:
        list[tuple[int, pd.DataFrame]]: A list of tuples, where each tuple contains a subject number (in order) and a pandas DataFrame of the loaded data.
        

    """
    if 'exp' not in kwargs:
        raise ExpTypeNotSpecifiedError
    else:
        exp = kwargs.pop('exp')

    if not os.path.isdir(path):
        raise FileNotFoundError(f"Directory not found: {path}")
    
    if exp == 'offline':
        data = _load_data_offline(path, *args, **kwargs)
    elif exp == 'online':
        data = _load_data_online(path, *args, **kwargs) # type: ignore
    else:
        raise InvalidExpTypeError
    return data


def _load_data_offline(path : str, sub_start : int, sub_end : int, exclude: list = []) -> list[tuple[int, pd.DataFrame]]:
    """
    Load data from CSV files for a range of subjects, excluding any specified in the exclude list.

    Args:
        path (str): The path to the directory containing the subject data.
        sub_start (int): The index of the first subject to load.
        sub_end (int): The index of the last subject to load.
        exclude (list, optional): A list of subject indices to exclude from the loaded data. Defaults to [].

    Returns:
        list[tuple[int, pd.DataFrame]]: A list of tuples, where each tuple contains a subject number and a pandas DataFrame of the loaded data.
    """
    data = []
    for i in range(sub_start,sub_end+1):
        if i in exclude: continue
        try:
            sub_data = pd.read_csv(os.path.join(path,f'sub-{i:03}',f'{i:03}_segmentation_data.csv'))
        except FileNotFoundError:
            raise FileNotFoundError(f"Segmentation data not found for subject-{i:03}")
        sub_data = sub_data.drop('Unnamed: 3',axis=1)

        # Subtract delay time for each story
        for j in range(5):
            tmp = sub_data.query(f"Trial == {j}")
            delay = tmp.loc[tmp.index[0],'begin_time'] # type: ignore
            for k in tmp.index:
                if not pd.isna(sub_data.loc[k,'Time']): sub_data.loc[k,'Time'] -= delay # type: ignore
            sub_data = sub_data.drop(index=tmp.index[0]) 
        sub_data = sub_data.drop('begin_time',axis=1)

        # print(sub_data)
        data.append((i,sub_data))

    return data

def _load_data_online(path: str, stories: list[str], exclude: dict[str, list] = {}, override: bool = False) -> list[tuple[int, pd.DataFrame]]:
    """
    Load data from online experiment results.

    Args:
        path (str): The path to the directory containing the data.
        story (str): The story name to be analyzed.
        exclude (list, optional): A list of files to exclude from loading. Defaults to [].
        override (bool, optional): Whether to override the cache and load new data. Defaults to False.

    Returns:
        list[tuple[int, pd.DataFrame, int]]: A list of tuples, where each tuple contains a subject number (in order) and a pandas DataFrame of the loaded data.
    """
    get_index = get_index_func(OFFLINE_EXP_INDEX_PATH)
    order_save_path = ONLINE_EXP_RANDOM_SEED_PATH
    cache_path = 'ButtonPress/.data_cache'
    story_order = ALL_STORIES
    num_participants = ONLINE_NUM_SUB

    data: list[tuple[int, pd.DataFrame]] = []

    if not os.path.isdir(cache_path): os.mkdir(cache_path)

    cache_name = encode_cache_name(stories)
    if not override and os.path.exists(os.path.join(cache_path,cache_name)):
        print('Data loaded from cache. If you want to override the cache to load new data, set override=True in load_data()')
        with open(os.path.join(cache_path,cache_name),'rb') as f:
            data, order = pickle.load(f)
            if len(stories) >= 3:
                np.savetxt(os.path.join(order_save_path, f'online_order.csv'), order, delimiter=' ', fmt='%s')
        return data

    order = np.empty((num_participants,5),dtype=object)
    order.fill('NaN')
    for story in stories:
        print(f'Loading {story} data...')

        if story in exclude.keys():
            exclude_by_story = exclude[story]
        else:
            exclude_by_story = []

        ind = story_order.index(story)
        sub_num = 0
        story_index = get_index(story)
        for file in sorted(os.listdir(os.path.join(path, story))):
            if '.csv' in file and not file.startswith('.'):
                try: 
                    sub_result_csv = pd.read_csv(os.path.join(path,story,file))
                except:
                    continue
                if sub_result_csv.shape[1] < 49: continue
                
                try:
                    if sub_result_csv['PROLIFIC_PID'].item() in ONLINE_SEG_NULL_EXCLUDE_BY_STORY[story]: 
                        print(f'Excluding {sub_result_csv["PROLIFIC_PID"].item()}')
                        continue
                except KeyError:
                    if sub_result_csv['participant'].item() in ONLINE_SEG_NULL_EXCLUDE_BY_STORY[story]: 
                        print(f'Excluding {sub_result_csv["participant"].item()}')
                        continue

                try:
                    with gzip.open(os.path.join(path,story,f'{file[:-4]}.log.gz'), 'rb') as f:
                        lines = [line.decode('utf-8') for line in f.readlines()]
                        text = (',').join(lines)
                        if f'{story}_female.mp3' in text: gender = 1
                        elif f'{story}_male.mp3' in text: gender = 0
                        else:
                            print(os.path.join(path,story,f'{file[:-4]}.log.gz'))
                            raise ValueError(f'File name not found in log file of {file[:-4]}')
                except:
                    print(f'Error: Log file not found for {file[:-4]}')
                    continue

                rsp = []
                
                if sub_result_csv['keyPress_Experiment'].item() == '[]': 
                    print(f'Warning: No responses for {file[:-4]}')
                    continue

                for t in sub_result_csv['keyPress_Experiment'].item()[1:-1].split(','):
                    rsp.append(float(t))
                if len(rsp) <= 4:
                    print(f'Warning: Too few responses({len(rsp)}) for {file[:-4]}')
                    continue 
                
                if ('PROLIFIC_PID' in sub_result_csv.columns and sub_result_csv['PROLIFIC_PID'].item() in exclude_by_story):
                    print(f'Excluding {sub_result_csv["PROLIFIC_PID"].item()} for {story}')
                    sub_result = {'Trial': [], 'Time': []} # type: ignore
                elif ('participant' in sub_result_csv.columns and sub_result_csv['participant'].item() in exclude_by_story):
                    print(f'Excluding {sub_result_csv["participant"].item()} for {story}')
                    sub_result = {'Trial': [], 'Time': []}
                else:                
                    sub_result = {'Trial': [ind] * len(rsp), 'Time': rsp}

                if len(data) < num_participants:
                    data.append((sub_num, pd.DataFrame(sub_result)))
                else:
                    data[sub_num] = (sub_num, pd.concat((data[sub_num][1].copy(), pd.DataFrame(sub_result)), axis=0, ignore_index=True))
                order[sub_num, ind] = f'{story_index},{gender}'
                sub_num += 1
        # import pdb; pdb.set_trace()
        # print(sub_num)
        if sub_num < num_participants: print(f'Warning: Incorrect number of subjects: {sub_num} for {story}')
    
    if len(stories) == 5:
        np.savetxt(os.path.join(order_save_path, f'online_order.csv'), order, delimiter=' ', fmt='%s')

    if (len(stories) == 1 or len(stories) == 5) and not override:
        with open(os.path.join(cache_path,cache_name),'wb') as f:
            pickle.dump((data, order), f)

    return data


def get_played_order(sub_num: int) -> list[tuple[str, int]] | None:
    """
    Read the stories an in-person subject actually heard, from the experiment's own record (<id>_exp_audio.csv).

    Args:
        sub_num (int): The in-person subject number.

    Returns:
        list[tuple[str, int]] | None: (story name, gender) for trials 1-4 in played order, 0 is Male and 1 is Female.
            None if the subject has no exp_audio file.
    """
    path = os.path.join(OFFLINE_SEG_DATA_PATH, f'sub-{sub_num:03}', f'{sub_num:03}_exp_audio.csv')
    if not os.path.exists(path):
        return None
    played = []
    for story_path in pd.read_csv(path)['Story_Path']:
        voice, file = story_path.split('/')[-2:]
        played.append((file[:-len('.wav')], int(voice == 'Female')))
    return played


def get_order(*args) -> np.ndarray:
    """
    Read a random seed file with the order of stories for each participant.

    For the in-person order file, each subject's row is replaced by the order they actually heard (get_played_order),
    since a session did not always follow the random seed file (sub-004 heard its 1st and 3rd stories swapped).

    Args:
        path (str, optional): The path to the random seed order file.

    Returns:
        np.ndarray: The contents of the CSV file as a numpy array.
    """
    if len(args) == 0: path = OFFLINE_EXP_ORDER_PATH
    else: path = args[0]
    order = np.array(pd.read_csv(path,header=None,delimiter=' '))
    if os.path.abspath(path) == os.path.abspath(OFFLINE_EXP_ORDER_PATH):
        to_index = get_index_func(OFFLINE_EXP_INDEX_PATH)
        for sub_num in range(order.shape[0]):
            played = get_played_order(sub_num)
            if played is not None:
                order[sub_num] = [to_index(story) for story, _ in played]
    return order


def get_name_func(*args) -> Callable[[int],str]:
    """
    Returns a function that takes in a story index and returns the corresponding story name.

    Args:
        index_path (str, optional): The file path to the CSV file containing the story index. 
                                    Defaults to 'Experiment/In_person/random_seed/5story_4stimulus_index.csv'.

    Returns:
        Callable: A function that takes in a string argument (story index) and returns a string (story name).
    """
    if len(args) == 0: index_path = 'Experiment/In_person/random_seed/5story_4stimulus_index.csv'
    else: index_path = args[0]
    index = pd.read_csv(index_path)
    def to_name(n : int) -> str:
        """ Takes in a story index and returns the corresponding story name. """
        if n >= index.shape[0]: raise StoryIndexNotFound(n)
        return index.loc[index['Index'] == n,'Story'].item()
    return to_name

def get_index_func(index_path: str) -> Callable[[str],int]:
    to_name = get_name_func(index_path)
    def to_index(name: str) -> int:
        """ Takes in a story name and returns the corresponding story index. """
        try:
            for i in range(100):
                if to_name(i) == name:
                    return i
        except StoryIndexNotFound:
            raise StoryNotFound(name)
        
        raise Exception('Unkown error')
    
    return to_index

def get_story_index_func(order_path: str, index_path: str, exp: str) -> Callable[[int,str],tuple[int,int]]:
    """
    Returns a function that maps a trial index and a story name to the corresponding index in the order file.

    Args:
        order_path (str): The path to the order file of random seed.
        index_path (str): The path to the index file of random seed.

    Returns:
        Callable: A function that takes an integer trial index and a string story name, 
                and returns the corresponding index and gender in the order file. 
                0 is Male and 1 is Female.
    """
    get_name = get_name_func(index_path)
    get_index = get_index_func(index_path)
    
    if exp == 'offline':
        order = get_order(order_path)
        def to_trial(idx: int, story_name: str) -> tuple[int, int]:
            """ Takes in the subject number and story name and return the trial number and gender of the story for the subject. 
                0 correspond to male and 1 correspond to female
                if not found, return (-1,-1)
            """
            played = get_played_order(idx)
            if played is not None:
                for i, (name, gender) in enumerate(played):
                    if name == story_name:
                        return (i+1, gender)
                return (-1,-1)
            sub_order = order[idx]
            for i in range(sub_order.shape[0]):
                if get_name(sub_order[i]) == story_name:
                    return (i+1, (i+idx)%2)
            return (-1,-1)
    elif exp == 'online':
        order = get_order(order_path)
        def to_trial(idx: int, story_name: str) -> tuple[int, int]:
            """
            Converts the given index and story name into a tuple representing the trial.

            Args:
                idx (int): The index of the trial.
                story_name (str): The name of the story.

            Returns:
                tuple[int, int]: A tuple containing the trial index and gender.
            """
            story_index = get_index(story_name)
            for j in range(order.shape[1]):
                index, gender = order[idx, j].split(',')
                if story_index == int(index):
                    return j, int(gender)
            raise StoryNotFound(story_name)
    
    return to_trial


if __name__ == '__main__':
    data_path = OFFLINE_SEG_DATA_PATH
    # data =load_data(data_path,1,11,[3], exp='offline')
    # print(len(data),data[-1])

    order_path = OFFLINE_EXP_ORDER_PATH
    index_path = OFFLINE_EXP_INDEX_PATH
    to_trial = get_story_index_func(order_path,index_path, exp='offline')
    to_name = get_name_func(index_path)
    print(to_name(4))


    # print(to_trial(1,'All_the_Lonely_People'))

    # online_path = '/Volumes/ezzyatlab/experiments/GPredicT/Experiment/Online/data'
    online_path = ONLINE_SEG_DATA_PATH
    stories = ALL_STORIES
    # stories = ['Rose_of_the_Evening']
    exclude_by_story = ONLINE_SEG_EXCLUDE_BY_STORY
    data = load_data(online_path, stories, exclude=exclude_by_story, exp='online', override=True)
    print(data[-1])
    print(len(data))

    to_trial = get_story_index_func(ONLINE_EXP_ORDER_PATH,index_path, exp='online')
    print(to_trial(0, 'Scenario_49'))
    print(to_trial(0, 'All_the_Lonely_People'))
