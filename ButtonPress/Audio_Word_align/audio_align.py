import os
import sys
import wave
import numpy as np
import pdb

sys.path.append('.')
from Experiment.In_person.initialization import get_stimuli
from ButtonPress.Audio_Word_align.p2fa import align
from Constants import AUDIO_PATH, TRANSCRIPT_PATH

class Story():
    """ 
    A class representing a story, which contains the path to its audio file and transcript.

    Args
        audio_path(str): The path to the audio file of the story.
        name(str): The name of the story, derived from the filename of the audio file.
        text_path(str): The path to the transcript file of the story.
    """

    def __init__(self,path):
        self.audio_path = path
        self.name = os.path.splitext(os.path.basename(path))[0]

    def set_text(self,path):
        self.text_path = path




def load_stories(audio_path: str, text_path: str,gender: str) -> list:
    """
    Load audio files and their corresponding transcripts into Story objects.

    Args:
        audio_path (str): The path to the directory storing audio files.
        text_path (str): The path to the location of transcripts.
        gender (str): The gender of the audios.

    Returns:
        list: A list of Story objects, each containing an audio file and its transcript.
    """
    practice_files, audio_files = get_stimuli(audio_path)

    stories = []
    for file in audio_files:
        stories.append(Story(os.path.join(audio_path,'Stimuli',gender,file)))

    for file in stories:
        tmp_path = os.path.join(text_path,f'{file.name}-preprocessed.txt')
        if os.path.exists(tmp_path):
            file.set_text(tmp_path)
        else:
            raise FileNotFoundError(f'Transcript not found for story: {file.name}')
        
    return stories

def calc_words_per_second(file: Story) -> float:
    """
    Calculates the number of words per second in an audio file.

    Args:
        file (Story): The Story object containing the audio and text paths.

    Returns:
        float: The number of words per second in the audio file.
    """
    audio_file = wave.open(file.audio_path, 'r')

    num_frames = audio_file.getnframes()
    frame_rate = audio_file.getframerate()

    duration_seconds = num_frames / float(frame_rate)

    story_file = open(file.text_path, 'r')
    story = story_file.read()
    num_words = len(story.split())

    story_file.close()
    audio_file.close()

    return num_words/duration_seconds


if __name__ =='__main__':
    audio_path = AUDIO_PATH
    text_path = TRANSCRIPT_PATH

    word_per_second_result = []

    for g in ['Male','Female']:
        stories = load_stories(audio_path,text_path,g)
        print([file.name for file in stories])

        override = False
        for file in stories:
            output_path = f'ButtonPress/output/{g}_{file.name}_output.txt'
            if not override and os.path.exists(output_path):
                print(f'Skipped {g} {file.name}, output exists')
                # continue
            
            print(file.name,g)
            print(file.audio_path)
            print(file.text_path)

            word_per_second_result.append(calc_words_per_second(file))

            # _, word_alignments, _ = align.align(file.audio_path, file.text_path)

            # with open(output_path, 'w') as f:
            #     for word in word_alignments:
            #         for item in word:
            #             f.write("%s, " % item)
            #         f.write('\n')
    
    print(np.mean(word_per_second_result))
    print(np.std(word_per_second_result))