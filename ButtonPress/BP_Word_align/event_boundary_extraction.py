import os, sys
import numpy as np
from scipy.signal import find_peaks, peak_prominences

sys.path.append(".")
from Constants import PLOT_PATH

TOKENS_PER_SENTENCE_ONE_SIDE = 8

# Default peak-detection parameters for the 'peak' mode (see extract_event_boundaries_peak).
DEFAULT_PROMINENCE = 0.20   # min height of a BPP peak above its surrounding valleys (BPP units)
DEFAULT_MIN_DISTANCE = TOKENS_PER_SENTENCE_ONE_SIDE  # min token separation between boundaries

def extract_event_boundaries(mode: str, story: str, exp: str = 'online', *args, save_path: str | None=None, discrete: bool=False) -> np.ndarray:
    """
    Extract event boundaries of a story from human segmentation data (Button Press Proportion).

    Modes:
        'peak' (default): Prominence-based peak detection. Returns the token
            indices of BPP local maxima whose prominence (height above the
            surrounding valleys) exceeds a threshold, spaced at least a minimum
            distance apart. Each returned index is guaranteed to be a true local
            maximum of the BPP signal (scipy.signal.find_peaks).
        'count': Extracts the top 'count' events. With discrete=True this now
            returns the top-'count' *true local maxima* (proper non-maximum
            suppression); with discrete=False it returns the raw top-'count'
            indices by BPP value.
        'threshold': Extracts events above a threshold value.

    Args:
        mode (str): The mode of extraction: 'peak' (recommended), 'count', or 'threshold'.
        story (str): The story to extract from.
        exp (str): The experiment type. Defaults to 'online'.
        save_path (str, optional): The path to access the button press proportion folder. Defaults to 'ButtonPress/plots'.
        discrete (bool, optional): Whether to generate discrete indices. Defaults to False.
                                   Ignored by 'peak' mode (find_peaks is inherently discrete).

        * Args for mode 'peak':
            prominence (float, optional): Min peak prominence. Defaults to DEFAULT_PROMINENCE.
            min_distance (int, optional): Min token separation. Defaults to DEFAULT_MIN_DISTANCE.
        * Args for mode 'count':
            count (int): The number of event boundaries to extract.
        * Args for mode 'threshold':
            threshold (float): The threshold value for event extraction.

    Returns:
        np.ndarray: A sorted array of event boundary indices.
    """
    if save_path is None:
        save_path = PLOT_PATH

    path = os.path.join(save_path, exp, 'ButtonPressProportion', f'{story}.txt')

    if mode == 'peak':
        return extract_event_boundaries_peak(path, *args) # type: ignore
    elif mode == 'count':
        return extract_event_boundaries_count(path, *args, discrete=discrete) # type: ignore
    elif mode == 'threshold':
        return extract_event_boundaries_threshold(path, *args, discrete=discrete) # type: ignore
    else:
        raise ValueError('Invalid mode.')


def _load_bpp(path: str) -> np.ndarray:
    """Load a button-press-proportion timeseries, tolerating whitespace- or comma-delimited files."""
    return np.loadtxt(path)


def extract_event_boundaries_peak(
    path: str,
    prominence: float = DEFAULT_PROMINENCE,
    min_distance: int = DEFAULT_MIN_DISTANCE,
) -> np.ndarray:
    """
    Extract event boundaries as prominent local maxima of the BPP signal.

    A token is a boundary if it is a local maximum whose prominence (height
    above the surrounding valleys) is at least `prominence`, with boundaries
    spaced at least `min_distance` tokens apart. Prominence is expressed in the
    natural units of BPP (the proportion of participants who segmented at that
    token), so `prominence=0.20` means "a peak rising >= 20 percentage points
    above its surrounding valleys."

    Args:
        path (str): Path to the button-press-proportion .txt file.
        prominence (float, optional): Minimum peak prominence. Defaults to DEFAULT_PROMINENCE.
        min_distance (int, optional): Minimum token separation. Defaults to DEFAULT_MIN_DISTANCE.

    Returns:
        np.ndarray: Sorted token indices of the selected boundaries.
    """
    bpp = _load_bpp(path)
    peaks, _ = find_peaks(bpp, distance=min_distance, prominence=prominence)
    return np.sort(peaks)


def extract_event_boundaries_count(path: str, count: int=30, discrete: bool=True) -> np.ndarray:
    """
    Extracts event boundaries from a given path and returns the sorted indices of the top 'count' events.

    Args:
        path (str): The path to the file containing the event data.
        count (int, optional): The number of event boundaries to extract. Defaults to 30.
        discrete (bool, optional): Whether to generate discrete indices. Defaults to False.
        
    Returns:
        np.ndarray: The sorted indices of the top 'count' events.
            If discrete, the top-'count' *true local maxima* (separated by at
            least TOKENS_PER_SENTENCE_ONE_SIDE tokens); may be fewer than 'count'
            if the signal has fewer separated local maxima.
    """
    bpp = _load_bpp(path)
    if discrete:
        # Proper non-maximum suppression: rank *local maxima* (not arbitrary
        # high-BPP samples) by height and keep the top `count`, enforcing the
        # minimum spacing. Each returned index is a true local maximum.
        peaks, _ = find_peaks(bpp, distance=TOKENS_PER_SENTENCE_ONE_SIDE)
        if len(peaks) == 0:
            return np.array([], dtype=int)
        top = peaks[np.argsort(bpp[peaks])[::-1][:count]]
        return np.sort(top)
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
    bpp = _load_bpp(path)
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
    print('peak (default):     ', extract_event_boundaries('peak', story, 'online'))
    print('peak (prom=0.15):   ', extract_event_boundaries('peak', story, 'online', 0.15))
    print('count 30:           ', extract_event_boundaries('count', story, 'online', 30))
    print('count 30 discrete:  ', extract_event_boundaries('count', story, 'online', 30, discrete=True))
    print('threshold 0.3:      ', extract_event_boundaries('threshold', story, 'online', 0.3))
    print('threshold 0.3 disc: ', extract_event_boundaries('threshold', story, 'online', 0.3, discrete=True))