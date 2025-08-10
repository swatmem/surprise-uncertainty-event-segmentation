import os, sys
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import pickle
from scipy import stats # type: ignore
import statsmodels.formula.api as smf # type: ignore

sys.path.append('.')
from Semantics.topic_model.subject_event_recall import get_all_sub_events, comp_recall_perf
from Constants import ALL_STORIES,TOPIC_MODEL_PATH, PRELIMINARY_RESULTS_PATH


def get_first_recalled_events(sub_event_recall: list[np.ndarray]) -> np.ndarray:
    """
    Extract the first recalled event for each participant.

    Args:
        sub_event_recall (list[np.ndarray]): A list where each element is a numpy array 
                                             representing the recalled events for a participant.

    Returns:
        np.ndarray: A numpy array containing the first recalled event for each participant. 
                    If a participant has no recalled events, the value will be -1.
    """
    return np.array([recall[0] if len(recall) > 0 else -1 for recall in sub_event_recall])
      
def plot_first_recalled_events(story: str, first_recall_prob_anyorder: np.ndarray, first_recall_prob_serial: np.ndarray, n_events: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Plot the first recalled events for a given story.
    
    Args:
        story (str): The title or identifier of the story.
        first_recall_prob_anyorder (np.ndarray): Array containing the probabilities of first recalls in any order.
        first_recall_prob_serial (np.ndarray): Array containing the probabilities of first recalls in serial order.
        n_events (int): The number of events in the story.
        
    Returns:
        np.ndarray: The probabilities of first recalls in any order.
        np.ndarray: The probabilities of first recalls in serial order.
    """
    plt.figure(figsize=(10, 6))
    plt.plot(range(n_events), first_recall_prob_anyorder, color='blue', label='Any Order')
    plt.plot(range(n_events), first_recall_prob_serial, color='red', label='In Order')
    plt.xticks(range(n_events), labels=[str(i) for i in range(n_events)])
    plt.xlabel('Story Event')
    plt.ylabel('Number of First Recalls')
    plt.title(f'First Recalled Events for {story}')
    plt.legend()
    
    if not os.path.exists(os.path.join(PRELIMINARY_RESULTS_PATH, 'first_recall')):
        os.makedirs(os.path.join(PRELIMINARY_RESULTS_PATH, 'first_recall'))
    plt.savefig(os.path.join(PRELIMINARY_RESULTS_PATH, 'first_recall', f'first_recall_{story}.png'), dpi=300)
    
    return first_recall_prob_anyorder, first_recall_prob_serial
    
def perform_paried_ttest(story: str, prob_anyorder: np.ndarray, prob_inorder: np.ndarray) -> tuple[float, float]:
    """
    Perform a paired t-test comparing the recall probabilities for 'anyorder' and 'inorder'.
    """
    t_stat, p_val = stats.ttest_rel(prob_anyorder, prob_inorder)
    print(f"T-Test for {story}: t-statistic = {t_stat:.4f}, p-value = {p_val:.4f}")
    return t_stat, p_val


def analyze_and_plot_for_all_stories():
    """
    Perform analysis and plot results for all stories.
    """
    all_first_recall_anyorder = []
    all_first_recall_inorder = []
    for story in ALL_STORIES:
        # Get subject recall data
        sub_event_recall_any = get_all_sub_events(story, version='anyorder')
        sub_event_recall_serial = get_all_sub_events(story, version='inorder')
        # Extract the first recalled event for each participant
        first_recalled_events_any = get_first_recalled_events(sub_event_recall_any)
        first_recalled_events_serial = get_first_recalled_events(sub_event_recall_serial)
        
        all_first_recall_anyorder.append((first_recalled_events_any == 0).astype(int))
        all_first_recall_inorder.append((first_recalled_events_any == 0).astype(int))
        
        # Load the number of original events for the story
        n_events = pickle.load(open(os.path.join(TOPIC_MODEL_PATH, story, f'bpp_events.pkl'), 'rb'))[0].shape[0]
        
        prob_anyorder = comp_recall_perf(first_recalled_events_any, n_events, binary=False)
        prob_inorder = comp_recall_perf(first_recalled_events_serial, n_events, binary=False)
        
        # Plot the distribution of first recalled events
        plot_first_recalled_events(story, prob_anyorder, prob_inorder, n_events)
        
    df = pd.DataFrame(columns=['story', 'version', 'recalled'])
    for i, story in enumerate(ALL_STORIES):
        df = pd.concat([df, pd.DataFrame({'story': [story]*len(all_first_recall_anyorder[i]), 'version': ['anyorder']*len(all_first_recall_anyorder[i]), 'recalled': all_first_recall_anyorder[i]})], ignore_index=True)
        df = pd.concat([df, pd.DataFrame({'story': [story]*len(all_first_recall_inorder[i]), 'version': ['inorder']*len(all_first_recall_inorder[i]), 'recalled': all_first_recall_inorder[i]})], ignore_index=True)
    df['recalled'] = df['recalled'].astype(int)
    df['version'] = df['version'].astype('category')
    


if __name__ == '__main__':
    analyze_and_plot_for_all_stories()
    # plt.show()