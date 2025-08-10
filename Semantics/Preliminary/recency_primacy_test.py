import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind # type: ignore
from scipy.special import logit # type: ignore
import statsmodels.formula.api as smf # type: ignore

sys.path.append('.')
from Semantics.topic_model.subject_event_recall import calc_mean_recall_perf
from Constants import ALL_STORIES, PRELIMINARY_RESULTS_PATH, ONLINE_EXP_VERSIONS_ALL

def plot_event_recall_perf(perf: np.ndarray, err: np.ndarray | None = None):
    """
    Plot the mean recall performance for a given story.
    
    Args:
        perf (np.ndarray): An array containing recall performance data.
    """
    plt.figure()
    x = np.arange(perf.shape[0])
    plt.plot(x, perf)
    if err is not None:
        plt.fill_between(x, perf - err, perf + err, color='gray', alpha=0.3)
    plt.xlabel('Event')
    plt.ylabel('Mean Recall Performance')
    
def primacy_effect(all_perf: list[np.ndarray], num_events: int = 1, alternative: str = 'greater'):
    """
    Calculate the primacy effect by comparing the performance on the first few events to the rest with independent t test.
    Args:
        all_perf (list[np.ndarray]): A list of numpy arrays where each array represents performance data.
        num_events (int, optional): The number of initial events to consider for the primacy effect. Defaults to 1.
        alternative (str, optional): Defines the alternative hypothesis for the t-test. 
                                    Options are 'greater', 'less', or 'two-sided'. Defaults to 'greater'.
    """
    p_events: list[int] = []
    rest: list[int] = []
    for perf in all_perf:
        p_events.extend(perf[:num_events])
        rest.extend(perf[num_events:])
    
    print('Primacy Effect')
    print(ttest_ind(p_events, rest, alternative=alternative))
    
def recency_effect(all_perf: list[np.ndarray], num_events: int = 1, alternative: str = 'greater'):
    """
    Analyzes the recency effect by comparing the performance on the most recent events 
    to the performance on the rest of the events with an independent t test.
    Args:
        all_perf (list[np.ndarray]): A list of numpy arrays where each array contains performance data.
        num_events (int, optional): The number of most recent events to consider. Defaults to 1.
        alternative (str, optional): Defines the alternative hypothesis for the t-test. 
                                    Options are 'greater', 'less', or 'two-sided'. Defaults to 'greater'.
    """
    r_events: list[int] = []
    rest: list[int] = []
    for perf in all_perf:
        r_events.extend(perf[-num_events:])
        rest.extend(perf[:-num_events])
    
    print('Recency Effect')
    print(ttest_ind(r_events, rest, alternative=alternative))

def prm_rec_linear_mixed(all_perf: list[np.ndarray], num_events: int = 1):
    """
    Test the primacy and recency effects using a linear mixed effects model.
    Args:
        all_perf (list[np.ndarray]): A list where each element is a numpy array representing performance metrics for different stories.
        num_events (int, optional): The number of events to consider for primacy and recency effects. Default is 1.
    Returns:
        smf.mixedlm: A fitted linear mixed effects model
    """
    df = pd.DataFrame(columns=['story', 'position', 'performance'])
    pos_func = lambda x: lambda l: '2primacy' if x < num_events else '3recency' if x >= l - num_events else '1rest'
    for i, perf in enumerate(all_perf):
        for j, p in enumerate(perf):
            df = pd.concat([df, pd.DataFrame({'story': [i], 'position': [pos_func(j)(perf.shape[0])], 'performance': [p]})], ignore_index=True)
    df['position'] = df['position'].astype('category')
    df['story'] = df['story'].astype('category')
    
    model = smf.mixedlm('performance ~ C(position)', df, groups='story')
    result = model.fit()
    print(result.summary())
    return result

def test_primary_recency_effect(num_events: int = 1, version: str = 'all'):
    """
    Tests the primary and recency effects on the recall performance of a set of stories.
    Args:
        num_events (int, optional): The number of events to consider for the 
                                    primacy and recency effects. Defaults to 1.
        version (str, optional): The version of the experiment data to use.
                                 Default is 'all'.
    """
    all_perf = []
    for story in ALL_STORIES:
        perf, err = calc_mean_recall_perf(story, binary=True, version=version)
        all_perf.append(perf)
        plot_event_recall_perf(perf, err)
        plt.title(story)
        plt.savefig(os.path.join(PRELIMINARY_RESULTS_PATH, 'recency_primacy', f'recall_perf_{story}.png'), dpi=300)
    
    # primacy_effect(all_perf, num_events=num_events)
    # recency_effect(all_perf, num_events=num_events)
    test_result = prm_rec_linear_mixed(all_perf, num_events=num_events)
    with open(os.path.join(PRELIMINARY_RESULTS_PATH, 'recency_primacy', f'mixedlm_result_{version}.txt'), 'w') as f:
        f.write(str(test_result.summary()))

if __name__ == '__main__':
    for version in ONLINE_EXP_VERSIONS_ALL:
        test_primary_recency_effect(version=version)
    plt.show()