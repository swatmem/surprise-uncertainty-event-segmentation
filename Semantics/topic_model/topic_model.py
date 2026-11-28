import os, sys
import numpy as np
import hypertools as hyp # type: ignore
import pickle
import json
from typing import Any

sys.path.append('.')
from Semantics.recall_data_utils import load_recall_data_by_story
from Constants import (
    SEMANTIC_PARAMS, 
    VECTORIZER_PARAMS, 
    STORY_WINDOW, 
    RECALL_WINDOW, 
    TOPIC_MODEL_PATH, 
    ALL_STORIES,
    TIMESTAMP_PATH,
    TRANSCRIPT_PATH,
    ONLINE_FR_DATA_PATH,
    END_CHAR,
    ONLINE_EXP_VERSIONS
)

def get_all_values_from_dict(d: dict[Any, list[Any]], keys: list[str] | None = None) -> list[Any]:
    """
    Get all values from a dictionary of lists.

    Args:
        d (dict[Any, list[Any]]): A dictionary of lists.
        keys (list[str] | None, optional): A list of keys to extract values from. If None, all values are extracted. Defaults to None.

    Returns:
        list[Any]: A list of all values in the dictionary.
    """
    if keys:
        return [val for key in keys for val in d[key]]
    else:
        return [val for values in d.values() for val in values]


def parse_sentences(text: str, end_char: list[str] = END_CHAR) -> list[str]:
    """
    Parse a given text into sentences based on specified ending characters.
    
    Args:
        text (str): The input text to be parsed into sentences.
        end_char (list[str], optional): A list of characters that denote the end of a sentence. 
                                        Defaults to ['.', '!', '?'].

    Returns:
        list[str]: A list of sentences parsed from the input text.
    """
    sentences = []
    tmp = []
    for word in text.split():
        tmp.append(word)
        if any(char in word for char in end_char):
            sentences.append(' '.join(tmp))
            tmp = []
    if tmp:  # text after the last ending character is a final sentence, not dropped
        sentences.append(' '.join(tmp))
    return sentences

def parse_sentence_tokens(story: str, end_char: list[str] = END_CHAR, save: str | None = None) -> tuple[list[str], list[tuple[int, int]]]:
    """
    Tokenizes the input text into sentences using a GPT-2 tokenizer and maps the token indices to corresponding sentences.
    
    Args:
        story (str): The name of the story whose transcript is to be processed.
        end_char (list[str], optional): A list of characters that denote the end of a sentence. Defaults to ['.', '!', '?'].
        save (str | None, optional): If provided, the token map will be saved to a JSON file at the specified path. The input parameter 
                                     should be the story name. Defaults to None.
        
    Returns:
        list[str]: list of sentences tokenized from the input text. The bahavior should be consistent with `parse_sentences`.
        list[tuple[int, int]]: A list of tuples where each tuple contains the start and end token indices for each sentence.
    """
    sentences = []
    token_map = []
    
    with open(os.path.join(TIMESTAMP_PATH, f"{story}_timestamp.pickle"),"rb",) as file:
        token_word_match = pickle.load(file)[0].match
    tmp = []
    
    i, j = 0, 0
    for token in token_word_match:
        txt = ''.join(token)
        tmp.append(txt)
        j += 1
        if any(char in txt for char in end_char):
            sentences.append(''.join(tmp))
            tmp = []
            token_map.append((i, j))
            i = j
    
    if save:
        json.dump(token_map, open(os.path.join(TOPIC_MODEL_PATH, save, 'token_map.json'), 'w'), indent=2)
        json.dump(sentences, open(os.path.join(TOPIC_MODEL_PATH, save, 'bound_sentences.json'), 'w'), indent=2)

    return sentences, token_map

def _save_story_token_map(stories: list[str]):
    """
    Run this function to save the token map from story words to sentences in consistence with timestamp files.

    Args:
        stories (list[str]): A list of stories to be tokenized.
    """
    for story in stories:
        sentence_tokens2, token_map = parse_sentence_tokens(story, save=story)
        print(token_map)

def extract_story_sentences(story: str) -> list[str]:
    """
    Extracts sentences from a preprocessed transcript of a given story.
    
    Args:
        story (str): The name of the story whose transcript is to be processed.
        
    Returns:
        list[str]: A list of sentences extracted from the transcript.
    """
    transcript_path = os.path.join(TRANSCRIPT_PATH, f'{story}-preprocessed.txt')
    
    with open(transcript_path, 'r') as f:
        text = f.read()
    sentence_tokens = parse_sentences(text)
    
    return sentence_tokens

def parse_window(text: list[str], window_size: int) -> tuple[list[str], list[tuple[int, int]]]:
    """
    Parses the input text into overlapping windows of a specified size.

    Args:
        text (list[str]): A list of strings representing the input text.
        window_size (int): The size of each window.

    Returns:
        list[str]: A list of strings representing the windows of the input text.
        list[tuple[int, int]]: A list of tuples containing the start and end indices of each window.
    """
    windows = []
    window_bounds = []
    for ix in range(1, window_size):
        start, end = 0, ix
        window_bounds.append((start, end))
        windows.append(' '.join(text[start:end]))

    for ix in range(len(text)):
        start = ix
        end = ix + window_size if ix + window_size <= len(text) else len(text)
        window_bounds.append((start, end))
        windows.append(' '.join(text[start:end]))

    return windows, window_bounds

def construct_story_model(text_windows: list[str]) -> np.ndarray:
    """
    Constructs a story model from a list of text windows.

    This function takes a list of text windows and processes them using 
    specified vectorizer and semantic parameters to generate a story model.

    Args:
        text_windows (list[str]): A list of text windows to be processed.

    Returns:
        np.ndarray: The constructed story model as a NumPy array.
    """
    # story_model = hyp.tools.format_data(
    #     text_windows,
    #     vectorizer=VECTORIZER_PARAMS,
    #     semantic=SEMANTIC_PARAMS,
    #     corpus=text_windows
    # )[0]
    story_model = construct_recall_model(text_windows, text_windows)
    return story_model

def construct_recall_model(recall_windows: list[str], text_windows: list[str]) -> np.ndarray:
    """
    Constructs a recall model based on the provided story model, recall windows, and text windows.

    Args:
        story_model (np.ndarray): The story model    
        recall_windows (list[str]): A list of strings representing the recall windows.
        text_windows (list[str]): A list of strings representing the text windows.

    Returns:
        np.ndarray: The constructed recall model
    """
    recall_model = hyp.tools.format_data(
        recall_windows,
        vectorizer=VECTORIZER_PARAMS,
        semantic=SEMANTIC_PARAMS,
        corpus=text_windows
    )[0]
    return recall_model

def build_story_topic_model(story: str) -> tuple[np.ndarray, dict[str, list[np.ndarray]]]:
    """
    Constructs a topic model for a given story and its recall data.
    This function performs the following steps:
    1. Extracts sentences from the story.
    2. Parses the sentences into text windows.
    3. Constructs a topic model based on the text windows.
    4. Loads recall data associated with the story.
    5. Constructs recall models based on the story model and recall data.
    6. Saves the story model and recall models to disk.
    
    Args:
        story (str): The story name
        
    Returns:
        np.ndarray: The constructed story model
        dict[list[np.ndarray]]: A dictionary containing the constructed recall models for each recall version.
    """
    # Construct story topic model
    sentences = extract_story_sentences(story)
    text_windows, window_bounds = parse_window(sentences, STORY_WINDOW)
    story_model = construct_story_model(text_windows)
    # plt.figure(); plt.imshow(story_model)
    
    # Recall transformation
    recall_path = ONLINE_FR_DATA_PATH
    versions = ONLINE_EXP_VERSIONS
    
    all_recall_models: dict[str, list[np.ndarray]] = dict()
    for version in versions:
        all_recall_models[version] = []
        recall_data = load_recall_data_by_story(story, recall_path, load_version=version)
        for i, recall in enumerate(recall_data['recall']):
            sentences = parse_sentences(recall)
            recall_windows, window_bounds = parse_window(sentences, RECALL_WINDOW)
            recall_model = construct_recall_model(recall_windows, text_windows)
            all_recall_models[version].append(recall_model)
    # for i in range(3):
    #     plt.figure()
    #     plt.imshow(all_recall_models[i])
    # plt.show()
    if not os.path.exists(os.path.join(TOPIC_MODEL_PATH, story)):
        os.makedirs(os.path.join(TOPIC_MODEL_PATH, story))
    with open(os.path.join(TOPIC_MODEL_PATH, story, f'story_model.pkl'), 'wb') as f:
        pickle.dump((story_model, text_windows, window_bounds), f)
    with open(os.path.join(TOPIC_MODEL_PATH, story, f'recall_models.pkl'), 'wb') as f:
        pickle.dump(all_recall_models, f)
    
    return story_model, all_recall_models
    
    
if __name__ == "__main__":
    stories = ALL_STORIES
    for story in stories:
        build_story_topic_model(story)
    # _save_story_token_map(stories)

    