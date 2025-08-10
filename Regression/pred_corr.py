import os,sys
import numpy as np
import pandas as pd
import pickle

sys.path.append('.')
from Constants import ALL_STORIES, PRED_ERR_RESULTS_PATH, MODEL_SORT, MODEL_SIZE

def pred_corr(story_name: str, model_size: str, sort: str, pred_path: str, save_path: str | None = None) -> np.ndarray:
    """
    Calculates the correlation matrix between prediction errors for a given story and sort.

    Args:
        story_name (str): The name of the story.
        model_size (str): The size of the GPT-2 model.
        sort (str): The sort of the story.
        pred_path (str): The path to the directory containing the prediction error pickle files.
        save_path (str | None, optional): The path to save the correlation matrix. Defaults to None.

    Returns:
        np.ndarray: The correlation matrix between prediction errors.
    """
    print(story_name)

    with open(os.path.join(pred_path,model_size,f'{story_name}_{sort}.pickle'),'rb') as f:
        pred_errors = pickle.load(f)
    
    PEMs = [pred_errors.Sur,pred_errors.Ent[1:],pred_errors.KLD,pred_errors.CE]
    
    corr_matrix = np.zeros((len(PEMs),len(PEMs)))


    for i in range(len(PEMs)):
        for j in range(len(PEMs)):
            corr_matrix[i,j] = np.corrcoef(PEMs[i],PEMs[j])[0,1]
    
    if save_path:
        np.savetxt(os.path.join(save_path,f'{story_name}_{sort}_pred_corr.txt'),corr_matrix)
    print(corr_matrix)
    return corr_matrix

def calc_pred_corr_by_story() -> np.ndarray:
    """
    Calculates the average prediction correlation across all stories.

    Returns:
        numpy.ndarray: A 4x4 array of average prediction correlations.
    """
    stories = ALL_STORIES
    sort = MODEL_SORT
    model_size = MODEL_SIZE
    pred_path = PRED_ERR_RESULTS_PATH
    save_path = 'Regression/pred_corr'

    output = np.zeros((4,4))

    for story_name in stories:
        output += pred_corr(story_name, model_size, sort, pred_path, save_path)

    output /= len(stories)
    np.savetxt(os.path.join(save_path,'mean_pred_corr.txt'),output)
    print('Average\n' + str(output))
    return output

if __name__ == '__main__':
    output = calc_pred_corr_by_story()