# GPredicT

This repository is the codebase for **Prediction Errors Determine Human Event Segmentation Patterns and Recall Performance in Narrative Listening**.

This project aims to study how humans encode narratives into discrete events. Behavioral data is collected from humans marking event boundaries when listening to narrative stimuli. The behavioral data are further compared with different prediction error measures of each narrative, which is derived by analyzing the last hidden layer of GPT-2.

## Environment Setup

### Using Conda

Create and activate the conda environment using the provided environment file:

```bash

conda env create -f requirements.yml

conda activate gpredict

```

## Constants

A centralized configuration file (`Constants.py`) that contains all project-wide constants, including:

- Story names and identifiers for the five main narratives
- Data paths for segmentation data
- Button press analysis paths and configurations
- Story word counts and other shared parameters

This file ensures consistency across all modules and simplifies path management throughout the project.

## ButtonPress

This directory contains scripts and packages for the analysis and visualization of the behavioral segmentation data.

Preprocess of the narrative and behavioral results by aligning the audio and transcript of each story using Forced Aligner.

It implements statistical analysis of the raw behavioral button press data, including:

- Button press distribution by each story/block
- Cross-analysis of the button press result by story and block

-**Button press proportion** analysis across participants

-**Button-Related Prediction Error (BRPE)** analysis picturing the prediction error measures around button press

- Analysis of the words most frequently marked as event boundaries

-**Pressed Words Analysis** (`Pressed_Words/`) for extracting and analyzing the most frequently pressed words across participants and stories

All plots are stored at [`ButtonPress/plots`](ButtonPress/plots).

## Prediction

Call OpenAI open-sourced GPT-2 model to analyze the prediction errors of each word in the narratives. The analysis is based on the last hidden layer of GPT-2 for each word, by feeding the prior context (with length <= 1024 tokens). Specifically, the extra large version of GPT-2 (GPT2 XL) is used in this project.

The output will included a csv file that includes the last hidden layer vector (~50,000 in size) of each word (tokenized using `GPT2Tokenizer`).

## Prediction Error

Calculation from the output layer of GPT-2 to the prediction error measures, which can further be compared with the behavioral result.

Four prediction error measures are implemented in the analysis:

1.**Surprisal** - Negative log probability of the observed word

2.**Entropy** - Uncertainty measure of the probability distribution

3.**Bayesian Surprise** - KL Divergence between consecutive word distributions

4.**Cross Entropy** - Combined entropy and KL divergence measure (later removed)

The core calculation functions are implemented in `CalcPredMeasures.py` with optimized NumPy operations. The visualization of the prediction errors is also implemented in this directory.

## Semantics

Components of the project that are related to processing the semantics of the texts.

**Preliminary** (`Preliminary/`) contains initial exploratory analyses:

- First recall analysis (`first_recall.py`)
- Lag analysis for memory performance (`lag_analysis.py`)
- Recency and primacy effects testing (`recency_primacy_test.py`)

**Topic Model** (`topic_model/`) provides topic modeling analysis:

- Core topic modeling implementation (`topic_model.py`)
- Model optimization and parameter tuning (`model_optimization.py`)
- Subject event recall analysis (`subject_event_recall.py`)
- Visualization of topic modeling results (`topic_model_visualization.py`)

**Memory Regression** (`memory_regression/`) includes regression analyses between memory performance and semantic features (prediction error measures):

- Topic-based regression analysis (`topic_regression.py`)

---

## About

The project is developed in Computational Memory Lab at Wesleyan University.

### Authors

- Yuxing Jared Yao
- Tina Tian Han
- Youssef Ezzyat, PhD

## References

- Kumar, M., Goldstein, A., Michelmann, S., Zacks, J. M., Hasson, U., & Norman, K. A. (2023). Bayesian surprise predicts human event segmentation in story listening. Cognitive science, 47(10), e13343.
- Heusser, A. C., Fitzpatrick, P. C., & Manning, J. R. (2021). Geometric models reveal behavioural and neural signatures of transforming experiences into memories. Nature Human Behaviour, 1–15.
