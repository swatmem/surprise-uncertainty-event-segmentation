import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
import pickle
import os,sys, pdb, time
from pathlib import Path
import concurrent.futures as cf
import torch
from transformers import GPT2Tokenizer

sys.path.append('.')
from Prediction_Error.CalcPredMeasures import PredMeasure
from Constants import ALL_STORIES, PRED_RESULTS_PATH, TIMESTAMP_PATH, PRED_ERR_RESULTS_PATH, MODEL_SIZE

def load_result(path: str) -> tuple:
    """
    Load word and distribution data from a file written using GPT-2.

    Args:
        path (str): The path to the file containing the data.

    Returns:
        tuple: A tuple containing two lists. The first list contains the words, and the second list contains the distances.
    """
    word = []
    dist = []
    with open(path,'r',encoding='utf-8') as f:
        for i,row in tqdm(enumerate(f)):
            if i % 2 == 0:
                word.append(row[:-1])
            else:
                rr = np.fromstring(row,sep=',')
                # print(rr.shape)
                if i == 1:
                    dist.append(rr)
                    dist = np.array(dist)
                dist = np.append(dist,[rr],axis=0)
                # print(dist.shape)
    return word,dist

def get_word_prob(word: str, pv: np.ndarray, tokenizer) -> float:
    """
    Returns the probability given word from the distribution of the previous word.

    Args:
        word (str): The word to get the probability for.
        pv (np.ndarray): The previous word's probability distribution.
        tokenizer: The tokenizer used to encode the word.

    Returns:
        float: The probability of the input word.
    """
    word_id = tokenizer.encode(word, return_tensors='pt')
    return pv[word_id[0,0]]


def load_preprocessed_result(story_name: str, result_path: str, timestamp_path: str, test: bool=False) -> tuple[list, np.ndarray]:
    """
    Load preprocessed result from the given result and timestamp paths, and align the data based on the groupings in timestamp.

    Args:
        story_name (str): Name of the story.
        result_path (str): Path to the preprocessed result file.
        timestamp_path (str): Path to the timestamp file.
        test (bool): Whether to run in test mode. Default is False.

    Returns:
        new_word (list): List of words.
        new_pv (numpy.ndarray): Array of probabilities.
    """
    chpt_path = Path('Prediction_Error') / '_tmp' / 'chpt.pickle'
    if not test:
        word, pv = load_result(result_path)

        # Retrieve the timestamp data to align
        with open(timestamp_path,'rb') as file:
            [timestamp, _] = pickle.load(file)

        chpt_path.parent.mkdir(parents=True, exist_ok=True)
        with open(chpt_path,'wb') as file:
            pickle.dump([word,pv,timestamp],file)
    else:
        with open(chpt_path,'rb') as file:
            [word,pv,timestamp] = pickle.load(file)

    # Account for alignment with lack of first word in gpt2 analysis
    if len(timestamp.match[0]) == 1:
        ii = 1
        new_pv = np.zeros((timestamp.count-1,50257))
        new_word = []
        start = 2
        words_prob = np.zeros(timestamp.count-2)
    else:
        ii = len(timestamp.match[0]) - 1
        new_pv = np.zeros((timestamp.count,50257))
        new_word = [timestamp.match[0][1]]
        start = 1
        words_prob = np.zeros(timestamp.count-1)

    index = 1
    new_pv[0] = pv[0]
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2')

    # Extrtact first words and corresponding distributions from each group in the match result
    try: 
        for group in timestamp.match[start:]:
            # new_pv[index] = pv[ii]
            group_len = len(group)

            # Resync for orphan tokens: the prediction stream (word/pv from
            # prediction_all.py) can contain a stray token -- e.g. a bare space
            # from a double space in the source text -- that has no corresponding
            # group in timestamp.match. If word[ii] is pure whitespace and does
            # not match this group's first sub-token, skip it (advance ii) without
            # consuming a group, so the cursor stays aligned. Guarded to
            # whitespace-only so a genuine misalignment still surfaces rather than
            # being silently masked. (Fixes the Scenario_49 -1 drift at "car. That's".)
            while (ii < len(word)
                   and word[ii].strip() == ""
                   and group[0].strip() != ""):
                ii += 1

            new_word.append(group[0])

            if group_len > 1:
                # Entropy / Bayesian surprise are read from the distribution AT the
                # word's final sub-token (pv[ii + group_len - 1]), NOT a length-
                # weighted average of the within-word sub-token distributions.
                # This stays within the word's own tokens (no look-ahead into the
                # next word) and needs no end-of-story guard. Surprisal of the word
                # still uses its first sub-token (via word[ii]).
                new_pv[index] = pv[ii + group_len - 1]
            else:
                new_pv[index] = pv[ii]

            words_prob[index-1] = get_word_prob(word[ii],new_pv[index-1],tokenizer)

            index += 1
            ii += len(group)

    except IndexError as e:
        print(IndexError,e)
        pdb.set_trace()
        
    # print(np.argmax(words_prob),np.max(words_prob))
    
    return new_word, new_pv, words_prob
    
def main(target_story: str = None, test: bool = False):
    result_folder = PRED_RESULTS_PATH
    timestamp_folder = TIMESTAMP_PATH
    save_folder = PRED_ERR_RESULTS_PATH
    override = True
    sort = False
    model_size = MODEL_SIZE

    if test: print(f'Test mode with {model_size}')
    else: print(f'Running with {model_size}')

    if not os.path.isdir(os.path.join(save_folder,model_size)): os.makedirs(os.path.join(save_folder,model_size))

    for f in os.listdir(result_folder):
        if not f'_{model_size}_' in f:
            continue
        if target_story != None:
            if not target_story in f:
                continue
        
        story_name = f.split("_gpt")[0]
        print(f'\n----{f.split(".")[0]}----')
        if f'{story_name}_{"sorted" if sort else "unsorted"}.pickle' in os.listdir(os.path.join(save_folder,model_size)) and not override and not test:
            print("Existed")
            continue
        text, pv, prob = load_preprocessed_result(
            story_name,
            os.path.join(result_folder,f'{story_name}_{model_size}_result.csv'),
            os.path.join(timestamp_folder,f'{story_name}_timestamp.pickle'),
            test=test
        )
        print(text[:5])
        print(len(text),pv.shape)
        print('Results loaded')
        S = PredMeasure(f.split('_gpt')[0],model_size,text,pv,prob,sort=sort)
        if not test: S.save(save_folder)
        print('Name:',S.name)
        print('Surprisal:',S.Sur.shape)
        print('Entropy:',S.Ent.shape)
        print('Cross Entropy:',S.CE.shape)
        print('KL Divergence:',S.KLD.shape)
        if not test: print('Measures saved')


if __name__ == '__main__':
    # Parallel processing of the results
    stories = ALL_STORIES
    with cf.ProcessPoolExecutor() as executor:
        executor.map(main,stories)
