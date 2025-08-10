import os, sys
import pandas as pd
import numpy as np
import math
from scipy.stats import entropy

def check_participant_similarity(sub_data: np.ndarray, story_name: str, bpp_path: str):
    """
    Calculates the similarity of a participant's data to a given story button press proportion.

    Args:
        sub_data (np.ndarray): The participant's data.
        story_name (str): The name of the story.
        bpp_path (str): The path to the story data.

    Returns:
        None
    """

    presses = np.nonzero(sub_data)[0]
    story_data = np.loadtxt(os.path.join(bpp_path,f'{story_name}.txt'))

    sampled_sub_data = np.zeros(presses.size*2+1)
    real_dist = np.zeros(presses.size*2+1)
    index = 0

    for press in presses:
        try:
            index += 1
            real_dist[index] = story_data[press]
            sampled_sub_data[index] = sub_data[press]

            index += 1
            real_dist[index] = story_data[-press]
            sampled_sub_data[index] = sub_data[-press]
        except IndexError:
            pass

    bce = np.zeros(real_dist.size)
    for i in range(real_dist.size):
        # if real_dist[i] == sampled_sub_data[i]:
        #     bce[i] = 0
        # else:
        #     bce[i] = abs(sampled_sub_data[i]-real_dist[i])**2
        if real_dist[i] == 0:
            bce[i] = 0
        else:
            bce[i] = -math.log(real_dist[i]) * sampled_sub_data[i]

    return bce.mean()

if __name__ == '__main__':
    bpp_path = 'ButtonPress/plots/ButtonPressProportion'
    subject = 1
    story_name = 'Desirees_Baby'
    sub_data = []
    with open(f'Classification/data/binary_seq/sub-{subject:03}_binseq.txt','r') as f:
        for i in range(4):
            sub_data.append(np.fromstring(f.readline(),dtype=int,sep=','))
    print(sub_data[0].shape)
    check_participant_similarity(sub_data[0], story_name, bpp_path)