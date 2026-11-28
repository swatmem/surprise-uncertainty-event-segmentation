import os, sys
import numpy as np
import pickle
from scipy.spatial.distance import cdist # type: ignore
from scipy.stats import wasserstein_distance # type: ignore
from tqdm import tqdm # type: ignore
from typing import Callable
import json

sys.path.append('.')
from brainiak.eventseg import event
from ButtonPress.BP_Word_align.event_boundary_extraction import extract_event_boundaries
from Semantics.topic_model.topic_model import get_all_values_from_dict
from Constants import TOPIC_MODEL_PATH, ALL_STORIES, STORY_WINDOW

k_trial_upper = 50 
EVENT_RANGE = np.arange(2, k_trial_upper+1)

def create_diag_mask(arr: np.ndarray, diag_start: int=0, diag_limit: int | None=None):
    """
    Create a boolean mask for the diagonals of a given 2D array.

    Args:
        arr (np.ndarray): The input 2D array for which the diagonal mask is to be created.
        diag_start (int, optional): The starting diagonal index. Defaults to 0.
        diag_limit (int | None, optional): The ending diagonal index. If None, it will be determined by the find_diag_limit function. Defaults to None.

    Returns:
        np.ndarray: A boolean mask array of the same shape as the input array, with True values on the specified diagonals.
    """
    diag_mask = np.zeros_like(arr, dtype=bool)
    if diag_limit is None:
        diag_limit = find_diag_limit(arr)

    for k in range(diag_start, diag_limit):
        ix = kth_diag_indices(diag_mask, k)
        diag_mask[ix] = True

    return diag_mask

def find_diag_limit(arr: np.ndarray) -> int:
    """
    Find the first diagonal in a 2D numpy array where all elements are non-positive.

    This function iterates over the diagonals of the input array, starting from the main diagonal (k=0) 
    and moving towards the upper-right corner (increasing k). It returns the index of the first diagonal 
    where all elements are non-positive.

    Args:
        arr (np.ndarray): A 2D numpy array to check the diagonals of.

    Returns:
        int: The index of the first diagonal where all elements are non-positive.
    """
    for k in range(arr.shape[0]):
        d = np.diag(arr, k=k)
        if ~(d > 0).any():
            return k
    raise ValueError('No diagonal limit found')

def kth_diag_indices(arr: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Get the indices of the k-th diagonal of a 2D numpy array.

    Args:
        arr (np.ndarray): A 2D numpy array from which to get the diagonal indices.
        k (int): The diagonal offset. k=0 refers to the main diagonal, k>0 refers to diagonals above the main diagonal, and k<0 refers to diagonals below the main diagonal.

    Returns:
        np.ndarray: The row indices of the k-th diagonal.
        np.ndarray: The column indices of the k-th diagonal.
    """
    row_ix, col_ix = np.diag_indices_from(arr)
    if k == 0:
        return row_ix, col_ix
    else:
        return row_ix[:-k], col_ix[k:]

def reduce_model(m: np.ndarray, ev: event.EventSegment) -> np.ndarray:
    """
    Reduce a model based on event labels.

    This function takes a model represented as a NumPy array and an event segment object,
    and reduces the model by averaging the rows of the model where the event segment
    labels are equal to 1.

    Args:
        m (np.ndarray): The model to be reduced, represented as a 2D NumPy array.
        ev (event.EventSegment): An event segment object containing event labels.

    Returns:
    np.ndarray: A reduced model where each row is the mean of the rows in the original
                model corresponding to event labels equal to 1.
    """
    weight = (np.round(ev.segments_[0]) == 1).astype(bool)
    reduced_model = np.array([m[wi, :].mean(axis=0) for wi in weight.T])
    return reduced_model

def reduce_arbitrary_model(m: np.ndarray, boundaries: np.ndarray, offset: int = STORY_WINDOW // 2) -> np.ndarray:
    """
    Reduces a sliding-window story model to one row per event by averaging the windows of each event.

    Event k spans sentences [starts[k], starts[k+1]), where starts = [0] + sorted(boundaries); the last event runs
    to the end of the story. Row r of the story model is the window covering sentences r-STORY_WINDOW+1 .. r (see
    topic_model.parse_window), so each event averages rows shifted by `offset`, i.e. the windows centred on the
    event's own sentences.

    Args:
        m (np.ndarray): The sliding-window story model (len(sentences) + STORY_WINDOW - 1 rows).
        boundaries (np.ndarray): Sentence indices where events 1..K-1 begin (sentence 0 excluded).
        offset (int, optional): Row shift from a sentence to the window centred on it. Defaults to STORY_WINDOW // 2.

    Returns:
        np.ndarray: The reduced model, one averaged row per event.
    """
    starts = [0] + sorted(int(b) for b in boundaries)
    ends = starts[1:] + [m.shape[0] - offset]
    return np.array([m[s + offset:e + offset].mean(axis=0) for s, e in zip(starts, ends)])
        

def get_event_times(ev: event.EventSegment) -> list[tuple[int, int]]:
    """
    Extracts the start and end times of events from an EventSegment object.

    Args:
        ev (event.EventSegment): An EventSegment object containing event data.

    Returns:
        list[tuple[int, int]]: A list of tuples where each tuple contains the start and end times (in indices) of an event.
    """
    event_times = []
    if (np.isnan(ev.segments_[0])).any():
        raise IndexError('Event segmentation failed')
    for s in ev.segments_[0].T:
        tp = np.where(np.round(s) == 1)[0]
        event_times.append((tp[0], tp[-1]))
    return event_times

def kmeans_optimize_model(topic_model: np.ndarray, event_range: np.ndarray) -> np.ndarray:
    """
    Optimize the number of events for a given topic model using Wasserstein distance.
    
    Args:
        topic_model (np.ndarray): A 2D array representing the topic model.
        event_range (np.ndarray): A 1D array of integers representing the range of event numbers to evaluate.
    
    Returns:
        np.ndarray: A 1D array of Wasserstein distances for each number of events in the event_range.
    """
    wd = np.zeros(len(event_range))
    corrmat = np.corrcoef(topic_model)
    
    for i, n_events in enumerate(tqdm(event_range, leave=False)):
        if n_events > topic_model.shape[0]:
            wd[i] = np.nan
            continue
        
        ev = event.EventSegment(n_events)
        ev.fit(topic_model)
        
        i1, i2 = np.where(np.round(ev.segments_[0]) == 1)
        w = np.zeros_like(ev.segments_[0])
        w[i1, i2] = 1
        mask = np.dot(w, w.T).astype(bool)

        # Create mask such that the maximum temporal distance 
        # for within and across correlations is the same
        local_mask = create_diag_mask(mask)
        
        within_vals = np.reshape(corrmat[mask*local_mask], -1) 
        across_vals = np.reshape(corrmat[~mask*local_mask], -1)
        try:
            wd[i] = wasserstein_distance(within_vals, across_vals)
        except ValueError:
            wd[i] = np.nan
    
    return wd

def adjust_model(topic_model: np.ndarray, n_events: int) -> tuple[np.ndarray, list[tuple[int, int]], event.EventSegment]:
    """
    Adjusts the given topic model by fitting it to a specified number of events.
    
    Args:
        topic_model (np.ndarray): The topic model to be adjusted.
        n_events (int): The number of events to fit the model to.
    
    Returns:
        reduced_model (np.ndarray): The reduced topic model after fitting.
        event_times (list[tuple[int, int]]): A list of tuples indicating the start and end times of each event.
        ev (event.EventSegment): The event segmentation object used for fitting.
    """
    ev = event.EventSegment(n_events)
    ev.fit(topic_model)
    reduced_model = reduce_model(topic_model, ev)
    
    event_times = get_event_times(ev)
    return reduced_model, event_times, ev

def get_sentence_index_for_word_token(story: str) -> Callable[[int], int]:
    """
    Returns a function that maps a word token index to its corresponding sentence index for a given story.
    
    Args:
        story (str): The name of the story for which the sentence indices are to be retrieved.
        
    Returns:
        Callable[[int], int]: A function that takes a word token index (int) and returns the corresponding sentence index (int).
    """
    sentence_indices = json.load(open(os.path.join(TOPIC_MODEL_PATH, story, 'token_map.json'), 'r'))
    
    def get_sentence_index_for_word_token_for_story(token_index: int) -> int:
        """
        Given a token index, determine the sentence index within a story.
        Args:
            token_index (int): The index of the token within the story.
        Returns:
            int: The index of the sentence containing the token.
        Raises:
            ValueError: If the token index exceeds the bounds of any sentence.
        """
        for i, (start, end) in enumerate(sentence_indices):
                if token_index >= start and token_index < end:
                    return i
        raise ValueError('Token index exceeds sentence bounds')
    
    return get_sentence_index_for_word_token_for_story

def get_word_tokens_for_sentence(story: str) -> Callable[[int], tuple[int, int]]:
    """
    Generate a function to retrieve word token indices for sentences in a given story.
    
    Args:
        story (str): The name of the story for which to generate the word token retrieval function.
        
    Returns:
        Callable[[int], tuple[int, int]]: A function that takes a sentence index and returns a tuple containing 
                                          the start and end word token indices for the specified sentence in the story.
    """
    sentence_indices = json.load(open(os.path.join(TOPIC_MODEL_PATH, story, 'token_map.json'), 'r'))
    
    def get_word_tokens_for_sentence_for_story(sentence_index: int) -> tuple[int, int]:
        """
        Retrieve the start and end word token indices for a given sentence in a story.
        Args:
            sentence_index (int): The index of the sentence for which to retrieve word token indices.
        Returns:
            tuple[int, int]: A tuple containing the start and end word token indices for the specified sentence.
        Raises:
            ValueError: If the sentence_index exceeds the bounds of the sentence_indices list.
        """
        
        if sentence_index >= len(sentence_indices):
            raise ValueError('Sentence index exceeds bounds')
        start, end = sentence_indices[sentence_index]
        return start, end
    
    return get_word_tokens_for_sentence_for_story

def adjust_bpp_models(topic_model: np.ndarray, story: str, n_events: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Adjust the topic model for a given story based on event boundaries extracted from button press data. The number
    of events is specified by the optimal number of events for the story model. The actual number of event boundaries
    extracted may be less than the optimal number of events because multiple event boundary points may fall within the
    same sentence.
    
    Args:
        topic_model (np.ndarray): The topic model to be adjusted.
        story (str): The name of the story to adjust the model for.
        n_events (int): The optimal number of events for the story model.
        
    Returns:
        np.ndarray: The reduced topic model after fitting.
        np.ndarray: An array of sentence indices corresponding to the event boundaries.
    """
    EXP_VERSION = 'online'
    event_boundaries = extract_event_boundaries('count', story, EXP_VERSION, n_events, discrete=True)
    
    sentence_event_boundaries = []
    get_token_sentence_index = get_sentence_index_for_word_token(story)
    for boundary in event_boundaries:
        sentence_event_boundaries.append(get_token_sentence_index(boundary))
    
    sentence_event_boundaries_unq = np.array(np.unique(sentence_event_boundaries))
    
    if sentence_event_boundaries_unq[0] == 0:
        sentence_event_boundaries_unq = sentence_event_boundaries_unq[1:]
    
    reduced_model = reduce_arbitrary_model(topic_model, sentence_event_boundaries_unq)
    
    return reduced_model, sentence_event_boundaries_unq

def fit_recall_models(
    events_opt_recall: list[int], recall_models: list[np.ndarray]
                      ) -> tuple[list[np.ndarray], list[list[tuple[int, int]]]]:
    """
    Fit recall models to the given events and return the fitted models, event times, and event segment models.
    
    Args:
        events_opt_recall (list): A list of optimal event numbers for each recall model.
        recall_models (list): A list of recall models to be adjusted.
        
    Returns:
        list[np.ndarray]: A list of fitted recall models.
        list[list[tuple[int, int]]]: A list of lists, where each inner list contains tuples representing the start and end times of recall events.
    """
    recall_events = []
    recall_event_times = []
    recall_eventseg_models = []

    for i, k in enumerate(events_opt_recall):
        try:
            m, _, ev = adjust_model(recall_models[i], k)
        except IndexError:
            print(f'Error fitting recall model {i}')
            continue
        recall_events.append(m)
        recall_times = get_event_times(ev)
        
        recall_event_times.append(recall_times)
        recall_eventseg_models.append(ev)
    
    return recall_events, recall_event_times

def get_average_recall_events(story_events: np.ndarray, recall_events: list[np.ndarray]) -> np.ndarray:
    """
    Calculate the average recall events for given story events and recall events.

    This function computes the average recall events by finding the best matching
    recall event for each story event based on the correlation distance. It then
    averages the recall events that match each story event.

    Args:
        story_events (np.ndarray): An array of story events.
        recall_events (list of np.ndarray): A list of recall events, where each recall event is an array.

    Returns:
        np.ndarray: An array of averaged recall events, where each element corresponds
                    to the average recall event for a story event.
    """
    matches = [np.argmax(1 - cdist(story_events, r, 'correlation'), axis=0) for r in recall_events]
    avg_recalls = [[] for _ in story_events] # type: ignore
    for match, r in zip(matches, recall_events):
        for i, m in enumerate(match):
            avg_recalls[m].append(r[i, :])

    avg_recall_events = np.array(list(map(lambda r: np.mean(r, 0) if len(r) > 0 else np.zeros((100,)), avg_recalls)))
    return avg_recall_events

def story_topic_model_optimization(story: str):
    """
    Optimize the topic model for a given story and save the optimized model and recall events.
    """
    print('Working on story model...')
    story_model, _, _ = pickle.load(open(os.path.join(TOPIC_MODEL_PATH, story, 'story_model.pkl'), 'rb'))
    wd = kmeans_optimize_model(story_model, EVENT_RANGE)
    events_opt = EVENT_RANGE[np.argmax(wd)]
    story_events, event_times, _ = adjust_model(story_model, events_opt)
        
    with open(os.path.join(TOPIC_MODEL_PATH, story, 'story_events.pkl'), 'wb') as f:
        pickle.dump((story_events, event_times), f)

    print('Working on BPP reduced models...')

    bpp_events, boundary_sentences = adjust_bpp_models(story_model, story, events_opt)
    with open(os.path.join(TOPIC_MODEL_PATH, story, 'bpp_events.pkl'), 'wb') as f:
        pickle.dump((bpp_events, boundary_sentences), f)
    
    print('Working on recall models...')
    
    recall_models = pickle.load(open(os.path.join(TOPIC_MODEL_PATH, story, 'recall_models.pkl'), 'rb'))
    ks = EVENT_RANGE

    events_opt_recall = dict()
    recall_events, recall_event_times = dict(), dict()
    for key in recall_models.keys():
        print(key)
        scores = []
        for rm in recall_models[key]:
            wd = kmeans_optimize_model(rm, ks)
            scores.append(wd)
        events_opt_recall[key] = [ks[np.argmax(s)] for s in scores]

        recall_events[key], recall_event_times[key] = fit_recall_models(events_opt_recall[key], recall_models[key])
    
    with open(os.path.join(TOPIC_MODEL_PATH, story, 'recall_events.pkl'), 'wb') as f:
        pickle.dump((recall_events, recall_event_times), f)
    
    print('Calculating average recall events...')
        
    avg_recall_events = get_average_recall_events(story_events, get_all_values_from_dict(recall_events))
    
    with open(os.path.join(TOPIC_MODEL_PATH, story, 'avg_story_recall.pkl'), 'wb') as f:
        pickle.dump(avg_recall_events, f) # type: ignore

    
if __name__ == '__main__':
    stories = ALL_STORIES
    for story in stories:
        print(f'Optimizing topic model for {story}...')
        story_topic_model_optimization(story)
    # story = 'All_the_Lonely_People'
    # story_topic_model_optimization(story)
    