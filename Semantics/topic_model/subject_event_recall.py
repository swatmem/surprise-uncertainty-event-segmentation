import os, sys
import numpy as np
import matplotlib.pyplot as plt
import pickle
from scipy.spatial.distance import cdist # type: ignore

sys.path.append('.')
from Semantics.topic_model.topic_model import get_all_values_from_dict
from Constants import ALL_STORIES, TOPIC_MODEL_PATH

def get_sub_events(story_events: np.ndarray, sub_events: np.ndarray) -> np.ndarray:
    """
    Matches subject recall events to story events based on correlation distance.

    Aegs:
        story_events (np.ndarray): An array of story events.
        sub_events (np.ndarray): An array of subject recall events to be matched to the story events.

    Returns:
        np.ndarray: An array of indices representing the best matching story event for each subject recall event.
    """
    matchmat = 1 - cdist(story_events, sub_events, 'correlation')
    return np.argmax(matchmat, axis=0)

def comp_recall_perf(event_recall: np.ndarray, n_events: int, binary: bool = True, threshold: int = 1) -> np.ndarray:
    """
    Compute recall performance for each event in the story.
    
    Args:
        event_recall (np.ndarray): Array containing subject event recall results.
        n_events (int): Total number of events in the story.
        binary (bool, optional): If True, convert performance scores to binary values above the threshold. If False, 
                                 return the raw event proportions. Default is True.
        threshold (int, optional): Threshold value for converting performance scores to binary. Default is 1.
        
    Returns:
        np.ndarray: Array containing the recall performance for each event.
    """
    perf = np.zeros(n_events)
    for i in range(n_events):
        perf[i] = np.sum(event_recall == i)
        
    if binary:
        perf[perf > threshold] = 1
    else:
        perf /= np.sum(perf)
        
    return perf

def _extract_sub_events_from_dict(sub_events_dict: dict, version: str = 'all') -> list[np.ndarray]:
    """
    Helper function that extracts subject recall events series based on the specified version.

    Args:
        sub_events_dict (dict): A dictionary containing sub-events.
        version (str, optional): The version of recall experiment to extract. 
                                 Must be one of 'all', 'anyorder', or 'inorder'. 
                                 Defaults to 'all'.
    Returns:
        list[np.ndarray]: A list of numpy arrays containing the extracted sub-events.
    """
    if version == 'all':
        return get_all_values_from_dict(sub_events_dict)
    elif version == 'anyorder' or version == 'inorder':
        return get_all_values_from_dict(sub_events_dict, [version])
    else:
        raise ValueError('Invalid version. Must be "all", "anyorder", or "inorder".')

def get_all_sub_events(story: str, version: str = 'all') -> list[np.ndarray]:
    """
    Get all subject recall events for a given story.
    
    Args:
        story (str): The name of the story for which to get subject recall events.
        version (str, optional): The version of the experiment data to use. Can be 'all', 'anyorder', or 'inorder'.
                                 Default is 'all'.
        
    Returns:
        np.ndarray: An array of all subject recall events for the story.
    """
    bpp_events, _ = pickle.load(open(os.path.join(TOPIC_MODEL_PATH, story, f'bpp_events.pkl'), 'rb'))
    sub_events_dict, _ = pickle.load(open(os.path.join(TOPIC_MODEL_PATH, story, f'recall_events.pkl'), 'rb'))
    
    sub_events = _extract_sub_events_from_dict(sub_events_dict, version)
    
    sub_event_recall = []
    for i in range(len(sub_events)):
        sub_event_recall.append(get_sub_events(bpp_events, sub_events[i]))
    
    return sub_event_recall

def calc_story_recall_event_mat(story: str, binary: bool = True, version: str = 'all') -> np.ndarray:
    """
    Calculate the story recall event matrix for a given story.
    This function loads story events and subject recall events from pickle files,
    computes the recall performance for each subject event, and returns a matrix
    representing the recall performance for all subjects
    
    Args:   
        story (str): The name of the story for which to calculate the recall event matrix.
        binary (bool, optional): If True, the recall performance is computed as a binary matrix.
                       If False, the recall performance is computed as a continuous matrix.
                       Default is True.
        version (str, optional): The version of the experiment data to use. Can be 'all', 'anyorder', or 'inorder'.
                                 Default is 'all'.
    Returns:
        np.ndarray: A matrix of shape (number of subjects, number of story events)
                    representing the recall performance for each subject event.
    """
    n_bpp_events = pickle.load(open(os.path.join(TOPIC_MODEL_PATH, story, f'bpp_events.pkl'), 'rb'))[0].shape[0]
    
    sub_event_recall = get_all_sub_events(story, version)
    
    sub_recall_perf = np.zeros((len(sub_event_recall), n_bpp_events))
    for i in range(len(sub_event_recall)):
        sub_recall_perf[i] = comp_recall_perf(sub_event_recall[i], n_bpp_events, binary=binary)
    
    return sub_recall_perf

def calc_mean_recall_perf(story: str, binary: bool = True, version: str = 'all') -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate the mean recall performance for a given story.
    
    Args:
        story (str): The name of the story for which to calculate the mean recall performance.
        binary (bool): If True, the recall performance is computed as a binary matrix.
                       If False, the recall performance is computed as a continuous matrix.
                       Default is True.
        version (str, optional): The version of the experiment data to use. Can be 'all', 'anyorder', or 'inorder'.
                                 Default is 'all'.
    Returns:
        np.ndarray: An array of mean recall performance for each story event.
    """
    perf = calc_story_recall_event_mat(story, binary=binary, version=version)
    return np.mean(perf, axis=0), np.std(perf, axis=0)/np.sqrt(perf.shape[0])

if __name__ == '__main__':
    for story in ALL_STORIES:
        perf = calc_story_recall_event_mat(story, binary=True)
    print(calc_story_recall_event_mat(story, version='anyorder').shape)