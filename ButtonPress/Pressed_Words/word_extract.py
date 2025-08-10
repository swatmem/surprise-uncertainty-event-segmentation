import os, sys
import pandas as pd
import numpy as np
import pickle

sys.path.append('ButtonPress/BP_Word_align')

def extract_most_pressed_words(story_name: str, bpp_path: str, timestamp_path: str, save_path: str | None = None, range: int = 0) -> list[list[str]]:
    """
    Extracts the most pressed words from a given story. The range parameter allows for the extraction of words before and after the most pressed word.

    Args:
        story_name (str): The name of the story.
        bpp_path (str): The path to the bpp file.
        timestamp_path (str): The path to the timestamp file.
        save_path (str, optional): The path to save the most pressed words. Defaults to None.
        range (int, optional): The range of words to extract. Defaults to 0.
    
    Returns:
        most_pressed (list): A list of the most pressed words in descending order.
    """
    print(f"Extracting most pressed words from {story_name}...")

    bpp = np.loadtxt(os.path.join(bpp_path,f'{story_name}.txt'))
    words = pickle.load(open(os.path.join(timestamp_path, f"{story_name}_timestamp.pickle"), "rb"))[0].wts['word']
    
    most_ind = np.argsort(bpp)[::-1]
    most_pressed = []

    for word in most_ind:
        left, right = word-range, word+range+1
        if left < 0:
            most_pressed.append(words[0:right])
        elif right > len(words):
            most_pressed.append(words[left:])
        else:
            most_pressed.append(words[left:right])


    if save_path is not None:
        if os.path.exists(save_path) is False:
            os.makedirs(save_path)
        with open(os.path.join(save_path, f'{story_name}_most_pressed.txt'), 'w') as f:
            for row in most_pressed:
                f.write(f"{' '.join(row[:range])}, {row[range]}, {' '.join(row[range+1:])}\n")

    return most_pressed


if __name__ == "__main__":
    all_stories = pd.read_csv('Experiment/In_person/random_seed/5story_4stimulus_index.csv')['Story'].tolist()

    exp = "online"
    timestamp_path = "ButtonPress/BP_Word_align/save"

    if exp == 'offline':
        bpp_path = 'ButtonPress/plots/ButtonPressProportion'
        save_path = 'ButtonPress/Pressed_Words/most_pressed_words'
    if exp == 'online':
        bpp_path = 'ButtonPress/plots/Online/ButtonPressProportion'
        save_path = 'ButtonPress/Pressed_Words/most_pressed_words_online'

    for story in all_stories:
        extract_most_pressed_words(story, bpp_path, timestamp_path, save_path, range=3)