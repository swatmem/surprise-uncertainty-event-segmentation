import os, sys
import numpy as np

sys.path.append(".")
from Constants import PLOT_PATH

TOKENS_PER_SENTENCE_ONE_SIDE = 8

def extract_event_boundaries(mode: str, story: str, exp: str, *args, save_path: str | None=None, discrete: bool=False) -> np.ndarray:
    """
    Extract event boundaries of a story from human segmentation data (Button Press Proportion). 
    
    Modes:
        'count': Extracts the top 'count' events.
        'threshold': Extracts events above a threshold value.
    
    Args:
        mode (str): The mode of extraction.
        story (str): The story to extract from.
        exp (str): The experiment type.
        save_path (str, optional): The path to access the button press proportion folder. Defaults to 'ButtonPress/plots'.
        discrete (bool, optional): Whether to generate discrete indices. Defaults to False.
    
        * Args for mode 'count':
            count (int): The number of event boundaries to extract.
        
        * Args for mode 'threshold':
            threshold (float): The threshold value for event extraction.
    
    Returns:
        np.ndarray: An array of event boundary indices.
    """
    if save_path is None:
        save_path = PLOT_PATH
        
    path = os.path.join(save_path, exp, 'ButtonPressProportion', f'{story}.txt')
        
    if mode == 'count':
        return extract_event_boundaries_count(path, *args, discrete=discrete) # type: ignore
    elif mode == 'threshold':
        return extract_event_boundaries_threshold(path, *args, discrete=discrete) # type: ignore
    else:
        raise ValueError('Invalid mode.')


def extract_event_boundaries_count(path: str, count: int=30, discrete: bool=True) -> np.ndarray:
    """
    Extracts event boundaries from a given path and returns the sorted indices of the top 'count' events.

    Args:
        path (str): The path to the file containing the event data.
        count (int, optional): The number of event boundaries to extract. Defaults to 30.
        discrete (bool, optional): Whether to generate discrete indices. Defaults to False.
        
    Returns:
        np.ndarray: The sorted indices of the top 'count' events. 
            If discrete, all indices are discontinuous but may be less than 'count'.
    """
    bpp = np.loadtxt(path, delimiter=',')
    if discrete:
        return np.sort(generate_discrete_indices(bpp, np.argsort(bpp, axis=0)[-count*5:], count=count))
    else:
        return np.sort(np.argsort(bpp, axis=0)[-count:])


def extract_event_boundaries_threshold(path: str, threshold: float=0.3, discrete: bool=True) -> np.ndarray:
    """
    Extracts event boundaries from a given path with segmentation above a threshold.

    Args:
        path (str): The path to the file containing the data.
        threshold (float, optional): The threshold value for event extraction. Defaults to 0.3.
        discrete (bool, optional): Whether to generate discrete indices or not. Defaults to False.

    Returns:
        np.ndarray: An array of event boundaries. 
    """
    bpp = np.loadtxt(path, delimiter=',')
    if discrete:
        return generate_discrete_indices(bpp, np.where(bpp > threshold)[0])
    else:
        return np.where(bpp > threshold)[0]

def generate_discrete_indices(bpp: np.ndarray, indices: np.ndarray, count: int=-1) -> np.ndarray:
    """
    Generate discrete indices based on the given bpp and indices arrays.

    Args:
        bpp (np.ndarray): The bpp array.
        indices (np.ndarray): The indices array.
        count (int, optional): The number of indices to extract. If -1, all indices are extracted. Defaults to -1.

    Returns:
        list: A list of discrete indices.
    """
    output = []
    added_range: list[tuple[int, int]] = []
    for index in indices:
        flag = False
        for (l, r) in added_range:
            if index >= l and index <= r:
                flag = True
                break
        if flag: continue
        added_range.append((index-TOKENS_PER_SENTENCE_ONE_SIDE, index+TOKENS_PER_SENTENCE_ONE_SIDE))
        output.append(index)
    
    if count > 0:
        return np.array(output[:count])
    else:
        return np.array(output)

if __name__ == '__main__':
    story = 'Scenario_49'
    print(extract_event_boundaries('count', story, 'online', 30))
    print(extract_event_boundaries('count', story, 'online', 30, discrete=True))
    print(extract_event_boundaries('threshold', story, 'online', 0.3))
    print(extract_event_boundaries('threshold', story, 'online', 0.3, discrete=True))