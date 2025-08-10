import os, sys
import numpy as np
from scipy.stats import ttest_ind # type: ignore

sys.path.append('.')
from Constants import ALL_STORIES, OFFLINE_BPP_PATH, ONLINE_BPP_PATH

def main():
    stories = ALL_STORIES

    corr = np.zeros(len(stories))

    for story in stories:
        offline_bpp = np.loadtxt(os.path.join(OFFLINE_BPP_PATH, f'{story}.txt'))
        online_bpp = np.loadtxt(os.path.join(ONLINE_BPP_PATH, f'{story}.txt'))
        
        corr[stories.index(story)] = np.corrcoef(offline_bpp, online_bpp)[0,1]
    
    print(story)
    print(corr)
    print(np.mean(corr), np.std(corr))
    return corr

if __name__ == "__main__":
    main()