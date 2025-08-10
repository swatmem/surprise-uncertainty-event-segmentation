import random
import os
import numpy as np
from itertools import combinations,permutations

def generate_combination(num_story : int, num_stimuli : int) -> list:
    """ Generate a list of possible combinations of num_stimuli stories chosen from num_story choices.
    """
    comb = []
    stories = np.arange(num_story).astype(str)
    poss_comb = list(combinations(stories,num_stimuli))
    for i in range(len(poss_comb)):
        comb.extend(list(permutations(poss_comb[i])))
    
    return comb

def save_rand_combination(num_story : int, num_stimuli : int, save_path : str) -> list:
    """ Save the randomized combinations
    """
    result = generate_combination(num_story,num_stimuli)

    random.shuffle(result)
    result = np.array(result)

    np.savetxt(os.path.join(savepath,'random_seed',f'{num_story}story_{num_stimuli}stimulus_combinations.csv'),result,fmt='%s')

    return result.tolist()


if __name__ == '__main__':
    # num_story stories available to choose
    # num_stimuli stories presented to each subject
    num_story = 5
    num_stimuli = 4
    savepath = 'Experiment/In_person'

    result = save_rand_combination(num_story, num_stimuli, savepath)
