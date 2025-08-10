import os, sys
import numpy as np
import pandas as pd
from transformers import GPT2Tokenizer

sys.path.append('.')
from Constants import TRANSCRIPT_PATH, ALIGNER_PATH

tokenizer = GPT2Tokenizer.from_pretrained('gpt2')

class Word_TS():
    """
    An object representing processed word timestamps.

    Attributes:
        wts(dict): A dictionary containing word, onset and offset timestamps.
        count(int): The number of words in the timestamps.
        sp(list): A list containing the number of tokens at each word.

    Methods:
        split(self, mat):
            Determines the number of tokens at each word.
    """

    def __init__(self, path: str):
        """
        Initializes the Word_TS object with the given path.

        Args:
            path (str): The path to the file containing the word timestamps.
        """
        self.wts = dict()
        self.wts['word'] = []
        self.wts['onset'] = []
        self.wts['offset'] = []

        ts_output = pd.read_csv(path,header=None)
        # print(ts_output.shape)
        for i in range(ts_output.shape[0]):
            if ts_output.loc[i,0] == 'sp':
                self.wts['offset'][-1] = ts_output.loc[i,2]
                # print(ts_output.loc[i])
                continue
            else:
                self.wts['word'].append(ts_output.loc[i,0])
                self.wts['onset'].append(ts_output.loc[i,1])
                self.wts['offset'].append(ts_output.loc[i,2])
        
        self.count = len(self.wts['word'])

    def split(self,mat: list):
        """
        Determines the number of tokens at each word.

        Args:
            mat (list): A list containing the tokens for each word.
        """
        self.match = mat
        self.sp = []
        for i in mat:
            self.sp.append(len(i))
        
        self.count = len(mat)

    def find_word_in_interval(self, side_interval: float, index: int, press_time: int) -> tuple:
            """
            Finds the indices of the words that fall within a given time interval around a specified index.

            Args:
                side_interval (float): The time interval to search on either side of the specified index.
                index (int): The index of the word to search around.

            Returns:
                tuple: A tuple containing the indices of the first and last words that fall within the specified time interval.
            """
            ii, ij = index, index
            while ii >= 0 and self.wts['offset'][ii] >= press_time - side_interval:
                ii -= 1
            while ij >= 0 and self.wts['onset'][ij] >= press_time + side_interval:
                ij += 1

            return ii, ij


def word_match(tokens: list[str], word_seq: list[str]) -> list[list[str]]:
    token_seq = []
    for i in tokens:
        token_seq.append(tokenizer.decode(i).upper())
    word_seq = [i.upper() for i in word_seq]
    word_len = len(word_seq)
    j = 1
    mat: list[list[str]] = [[] for i in range(word_len)]
    for i in token_seq:
        if j == word_len-1:
            mat[j].append(i)
            continue
        
        elif (((i in word_seq[j-1])) or (not any(char.isalnum() for char in i))):
            mat[j-1].append(i)
        elif (word_seq[j] in i[1:]) or (i[1:] in word_seq[j]):
            mat[j].append(i)
            j += 1
        elif (word_seq[j+1] in i[1:]) or (i[1:] in word_seq[j+1]):
            mat[j+1].append(i)
            j += 2
        else:
            print(i)
            print(word_seq[max(j-3, 0):j], word_seq[j], word_seq[j+1:min(j+4, word_len)])
            print(mat[max(j-3, 0):j-1], mat[j-1], mat[j])
            raise ValueError ("Exception: Condition not inclusive")

    for j in range(len(mat)):
        if mat[j] == []:
            mat[j].append(mat[j-1][-1])
            mat[j-1].pop(-1)
            print(mat[j-1:j+1])
            # raise ValueError

    return mat
    


def word_match_story(script_path: str, aligner_path: str) -> Word_TS:
    """    
    Matches the tokens with words onsets derived by the aligner and returns the timestamp, mat, and length of token sequence.
    Words duration are splitted in half if the word is tokenized into two tokens.

    Args:
        script_path (str): The path of the transcript of the story.
        aligner_path (str): The path of the aligned time stamp file.

    Returns:
        A Word_TS object containing the matched tokens and words.
    """
    # Use GPT2 tokenizer to tokenize the same script and create a list of tokens
    with open(script_path,'r') as file:
        sent = file.read()
        if sent.startswith(' '): sent = sent[1:]
    tokens = tokenizer.encode(sent, return_tensors='pt')

    # Read the aligner path and read word stamp data with Word_TS object
    timestamp = Word_TS(aligner_path)

    
    # Match the tokens with words derived by the aligner
    mat = word_match(tokens[0],timestamp.wts['word'])
    
    timestamp.split(mat)

    return timestamp
        

if __name__ == '__main__':
    script_path = os.path.join(TRANSCRIPT_PATH, 'Scnenario_49-preprocessed.txt')
    aligner_path = os.path.join(ALIGNER_PATH, 'Female_Scnenario_49_output.txt')
    ts= word_match_story(script_path,aligner_path)
    print(ts.match[:10],', ...')