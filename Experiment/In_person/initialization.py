import os
import pandas as pd
import numpy as np
import random

def get_stimuli(path : str):
    """Get the current practice stories and experimental stories
    """
    practice = os.listdir(os.path.join(path,'Practice'))
    stimuliFemale = os.listdir(os.path.join(path,'Stimuli','Female'))
    stimuliMale = os.listdir(os.path.join(path,'Stimuli','Male'))
    # stimuli.remove('Practice')
    if '._.DS_Store' in practice: practice.remove('._.DS_Store')
    for k in practice:
        if k.startswith('.'): practice.remove(k)
    for k in stimuliFemale:
        if k.startswith('.'): stimuliFemale.remove(k)
    for k in stimuliMale:
        if k.startswith('.'): stimuliMale.remove(k)

    if len(stimuliMale) != len(stimuliFemale):
        raise FileNotFoundError('Audio files do not match in Male and Female folder')

    return (practice,stimuliFemale)

def dir_exist(path : str) -> bool:
    """ Checks if a dir exists. If exists, return True. Otherwise returns False and make the dir.
    """
    flag = os.path.exists(path)
    if not flag: os.mkdir(path)
    return flag

def retr_rand_seed(experiment_path : str, stimuli : list, nStimuli : int):
    """ Retrieve the random seed table given the total number of stories and expected stimuli number
    """
    nStory = len(stimuli)
    path = os.path.join(experiment_path, 'random_seed')
    if not dir_exist(path):
        poss_comb = save_rand_combination(nStory, nStimuli, experiment_path)
        raise FileNotFoundError(f'Random seed file not found in {path}')
    else:
        poss_comb = np.loadtxt(os.path.join(path, f'{nStory}story_{nStimuli}stimulus_combinations.csv'),dtype=int).tolist()
        new_stimuli = retr_story_order(path,stimuli,nStimuli)
        
    return poss_comb,new_stimuli

def retr_story_order(path : str, stimuli : list, nStimuli : int):
    """ Check for the first-time stories and order and rearrange stimuli"""
    try:
        indexing = pd.read_csv(os.path.join(path, f'{len(stimuli)}story_{nStimuli}stimulus_index.csv'))
        temp_stimuli = []
        for s in indexing['Story']:
            if any(s in n for n in stimuli):
                temp_stimuli.append(f'{s}.wav')
            else:
                raise Exception('Stories and random seed do not match')
        stimuli = temp_stimuli
        del temp_stimuli
    except FileNotFoundError:
        with open(os.path.join(path, f'{len(stimuli)}story_{nStimuli}stimulus_index.csv'),'w') as file:
            file.write('Index,Story\n')
            for idx,story in enumerate(stimuli):
                name = os.path.basename(story).split('.')[0]
                file.write(f'{idx},{name}\n')
    return stimuli


def randomize_exp_config(id : str, practice : list, stimuli : list, path : str, override : bool = False):
    """ Generate the experimental config file for subject and store the results in the subjects folder.
    """
    save_path = os.path.join(path,'data',f'sub-{id}')
    dir_exist(save_path)
    if not override and os.path.exists(os.path.join(save_path,f'{id}_prac_audio.csv')):
        print(f'{id} config already exists.')
        return 0
    else: print(f'Generating for {id}', end='')


    # Randomize stimuli
    # random.shuffle(stimuli)
    nStimuli = 4
    if nStimuli > len(stimuli):
        raise ValueError('Invalid number of stimuli')
    else:
        poss_comb, stimuli = retr_rand_seed(experiment_path,stimuli,nStimuli)

    # Randomly choose a practice story
    # real_practice = random.choice(practice)
    real_practice = practice[int(id) % 3]
    practice_df = pd.DataFrame({'Story_Path' : [os.path.join('audio','Practice',real_practice)]})
    practice_df.to_csv(os.path.join(save_path,f'{id}_prac_audio.csv'),index=False)
    # print(practice_df)

    # Randomly arrange experimental stimuli
    exp_df = pd.DataFrame(columns=['Story_Path'])
    if int(id) % 2: fix = 1
    else: fix = 0
    for i in poss_comb[int(id)]:
        if fix:
            Voice = 'Female'
            fix = 0
        else:
            Voice = 'Male'
            fix = 1
        exp_df = pd.concat([exp_df,pd.DataFrame({'Story_Path' : [os.path.join('audio','Stimuli',Voice,stimuli[i])]})],axis=0,ignore_index=True)
    exp_df.to_csv(os.path.join(save_path,f'{id}_exp_audio.csv'),index=False)
    # print(exp_df)
    print('\tsucceeded')

if __name__ == '__main__':
    from random_seed import save_rand_combination
    
    experiment_path = 'Experiment/In_person'
    dir_exist(os.path.join(experiment_path,'data'))
    if not dir_exist(os.path.join(experiment_path,'audio')):
        raise FileNotFoundError("Audio files not found")

    audio_path = os.path.join(experiment_path,'audio')
    print('Audio Path: ',audio_path)
    practice, stimuli = get_stimuli(audio_path)
    print('Practice stories:\n' + '\n'.join(practice)+'\n')
    print('Experimental stories:\n' + '\n'.join(stimuli)+'\n')

    override = False
    for i in range(0,11):
        randomize_exp_config(f'{i:03}',practice,stimuli,experiment_path,override)