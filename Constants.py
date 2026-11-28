import os, sys
import json

sys.path.append('Prediction_Error')

# Story names
ALL_STORIES = [
    "Scenario_49",
    "All_the_Lonely_People",
    "Rose_of_the_Evening",
    "No_Forwarding_Address",
    "Desirees_Baby",
]

# Data
SEG_DATA_PATH = "?"; print("Please set SEG_DATA_PATH to the directory containing segmentation data.")
ONLINE_SEG_DATA_PATH = os.path.join(SEG_DATA_PATH, "online", "data")
OFFLINE_SEG_DATA_PATH = os.path.join(SEG_DATA_PATH, "in_person", "data")
ONLINE_FR_DATA_PATH = "?"; print("Please set ONLINE_FR_DATA_PATH to the directory containing online free recall data.")

# Button Press
ALIGNER_PATH = "ButtonPress/output"
TRANSCRIPT_PATH = "ButtonPress/Transcripts"
TIMESTAMP_PATH = "ButtonPress/BP_Word_align/save"
OFFLINE_BPP_PATH = "ButtonPress/plots/ButtonPressProportion"
ONLINE_BPP_PATH = "ButtonPress/plots/Online/ButtonPressProportion"
PLOT_PATH = "ButtonPress/plots"
ONLINE_PLOT_PATH = "ButtonPress/plots/Online"
TOKEN_MEASURES_PATH = "revision/token_measures"
PRESSED_WORDS_PATH = "ButtonPress/Pressed_Words"
STORY_WORD_COUNTS = {
    "Desirees_Baby": 2154,
    "Rose_of_the_Evening": 2684,
    "Scenario_49": 1605,
    "All_the_Lonely_People": 2318,
    "No_Forwarding_Address": 2141,
}
OFFLINE_CROSS_VAL_PATH = 'Regression/cross_val_results'

OFFLINE_SUB_BRPE_RESULTS_PATH = os.path.join(PLOT_PATH, "BRPE_result/gpt2-xl/sub-result")
ONLINE_BRPE_RESULTS_PATH = os.path.join(ONLINE_PLOT_PATH, "BRPE_result/gpt2-xl")
ONLINE_SUB_BRPE_RESULTS_PATH = os.path.join(ONLINE_BRPE_RESULTS_PATH, "sub-result")

# In-Person Segmentation Experiment
OFFLINE_EXP_RANDOM_SEED_PATH = "Experiment/In_person_segmentation/random_seed"
AUDIO_PATH = os.path.join(SEG_DATA_PATH, "audio")
OFFLINE_EXP_ORDER_PATH = os.path.join(OFFLINE_EXP_RANDOM_SEED_PATH, "5story_4stimulus_combinations.csv")
OFFLINE_EXP_INDEX_PATH = os.path.join(OFFLINE_EXP_RANDOM_SEED_PATH, "5story_4stimulus_index.csv")
OFFLINE_EXP_EXCLUDE = [3]
OFFLINE_SUB_START = 1
OFFLINE_SUB_END = 40

# Online Segmentation Experiment
ONLINE_EXP_RANDOM_SEED_PATH = "Experiment/Online_segmentation/SuppFiles"
ONLINE_EXP_ORDER_PATH = os.path.join(ONLINE_EXP_RANDOM_SEED_PATH, "online_order.csv")
ONLINE_EXP_INDEX_PATH = os.path.join(ONLINE_EXP_RANDOM_SEED_PATH, "5story_4stimulus_index.csv")
ONLINE_NUM_SUB = 200
ONLINE_SEG_EXCLUDE_BY_STORY = {
    "Rose_of_the_Evening": [],
    "Desirees_Baby": [],
    "No_Forwarding_Address": ["5d6f332829c25100188a4a27"],
    "All_the_Lonely_People": [],
    "Scenario_49": [],
}
ONLINE_SEG_NULL_EXCLUDE_BY_STORY = {
    "Rose_of_the_Evening": ["65c63d2d75830293a68fb72d", "5d2df867d7cc160019673031"],
    "Desirees_Baby": ["6278700097208c3f1b717481"],
    "No_Forwarding_Address": [],
    "All_the_Lonely_People": [],
    "Scenario_49": [],
}
ONLINE_EXP_VERSIONS = ["anyorder", "inorder"]
ONLINE_EXP_VERSIONS_ALL = ['all'] + ONLINE_EXP_VERSIONS
ONLINE_CROSS_VAL_PATH = 'Regression/cross_val_results_online'
ONLINE_CROSS_VAL_GROUP_PATH = 'Regression/cross_val_vgroup_results'

# Online Free Recall Experiment
ONLINE_FR_EXCLUDE = json.load(open('Experiment/Online_free_recall/exclude_participant.json'))

# Prediction Error
PRED_RESULTS_PATH = "Prediction/results"
PRED_ERR_RESULTS_PATH = "Prediction_Error/PredMeasureResults"
# Measures with the token alignment fixed (each word scored under the distribution that predicts it);
# the pickles in PRED_ERR_RESULTS_PATH are one to two words stale. Used by the revision/ analyses.
PRED_ERR_ALIGNED_RESULTS_PATH = "Prediction_Error/PredMeasureResults_aligned"
TSI_DRIFT = 0.1  # transient-increase drift for the revision/ analyses (the original figures used 0.03)
MODEL_SIZE = "gpt2-xl"
MODEL_SORT = "unsorted"
PEMs = ["Surprisal", "Entropy", "Bayesian Surprise"]

# Semantics
END_CHAR = [".", "!", "?"]
ELIMINATED_SYMBOLS = {"!", "?", ".", ",", " ", "(", ")", "'", '"', "$"}
RECALL_EMBEDDING_PATH = 'Semantics/Embeddings/recall_embeddings'
PRELIMINARY_RESULTS_PATH = 'Semantics/Preliminary/results'

# Topic Model
TOPIC_MODEL_PATH = 'Semantics/topic_model/results'
## text vectorizer parameters
VECTORIZER_PARAMS = {
    'model': 'CountVectorizer',
    'params': {
        'stop_words': 'english'
    }
}
## topic model parameters
SEMANTIC_PARAMS = {
    'model': 'LatentDirichletAllocation',
    'params': {
        'n_components': 100,
        'learning_method': 'batch',
        'random_state': 0
    }
}
STORY_WINDOW = 10
RECALL_WINDOW = 5

def _find_missing_paths():
    variable_names = globals().keys()
    path_names = [v for v in variable_names if v.lower().endswith('path')]
    missing_paths = []
    for vpath in path_names:
        path = globals()[vpath]
        if not os.path.exists(path):
            print(f"Missing path: {path}")
            missing_paths.append(path)
    return missing_paths

def _create_missing_paths(missing_paths):
    for path in missing_paths:
        os.makedirs(os.path.dirname(path), exist_ok=True)

if __name__ == "__main__":
    missing_paths = _find_missing_paths()
    if missing_paths and input('Create all missing paths? (y/n)') == 'y':
        _create_missing_paths(missing_paths)