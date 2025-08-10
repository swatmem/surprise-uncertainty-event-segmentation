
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

---

<!-- TOC -->

- [GPredicT](#gpredict)
  - [Environment Setup](#environment-setup)
    - [Using Conda](#using-conda)
  - [Constants](#constants)
  - [ButtonPress](#buttonpress)
  - [Experiment](#experiment)
    - [Event Segmentation Experiment](#event-segmentation-experiment)
      - [In-person](#in-person)
      - [In-person 2.0](#in-person-20)
      - [Online](#online)
    - [Free Recall Experiment](#free-recall-experiment)
  - [Prediction](#prediction)
  - [Prediction Error](#prediction-error)
  - [Regression](#regression)
  - [Semantics](#semantics)
  - [About](#about)
    - [Authors](#authors)
  - [References](#references)

<!-- TOC -->

## Constants

A centralized configuration file (`Constants.py`) that contains all project-wide constants, including:

- Story names and identifiers for the five main narratives
- Data paths for segmentation data (online and offline)
- Button press analysis paths and configurations
- Story word counts and other shared parameters

This file ensures consistency across all modules and simplifies path management throughout the project.

## ButtonPress

This directory contains scripts and packages for the analysis and visualization of the bahavioral segmentation data.

Preprocess of the narrative and behavioral results by aligning the audio and transcript of each story using Forced Aligner.

It implements statistical analysis of the raw behavioral button press data, including:

- Button press distribution by each story/ block
- Cross-analysis of the button press result by story and block
- Comparison between results of the in-person and online versions of the experiment

-**Button press proportion** analysis across participants

-**Button-Related Prediction Error (BRPE)** analysis picturing the prediction error measures around button press

- Analysis of the words most frequently marked as event boundaries

-**Pressed Words Analysis** (`Pressed_Words/`) for extracting and analyzing the most frequently pressed words across participants and stories

All plots are stored at [`ButtonPress/plots`](ButtonPress/plots). Online version of the results are stored at [`ButtonPress/plots/online`](ButtonPress/plots/online).

## Experiment

### Event Segmentation Experiment

The PsychoPy experiment files are stored in this directory. The experiment plays audio of narratives and participants are asked to press `space` at perceived event boundaries. The time information of each button press is collected. The audios are controlled using AI text2speech ([Murf](Murf.ai)).

A total of 5 narratives (10-15 min) are selected for the main task, with 3 practice story choices (~2 min). The stimuli are intended to be diverse and covers different categories, styles, perspectives, etc. The influence of the characteristics of the narratives will also be investigated.

Two stages of the experiments are included:

#### In-person

Run using PsychoPy version 2022.2.4. Participants are presented with *one* practice story and *four* main stories. The orders and choices are randomized.

#### In-person 2.0

An updated version of the in-person experiment with improved design and implementation. Includes:

- Enhanced initialization procedures (`initialization.py`) for better experiment setup
- Improved randomization system (`random_seed.py`) for counterbalancing
- Updated PsychoPy experiment file (`Lab_Audio_Segment.psyexp`)
- Better instruction handling and experimental flow
- Streamlined data collection protocols

#### Online

Run on [Pavlovia](pavlovia.org) using PsychoPy version 2023.2.2 in *JavaScript*. Participants are presented with *one* practice story and *one* main story. Recruiting is carried out using [Prolific](https://www.prolific.com) with automatic redirect integration.

### Free Recall Experiment

The free recall experiment is designed to investigate the memory of the narratives. Participants are asked to recall the narratives they listened to. The narrative stimuli are the same ones used in the Segmentation Experiment.

This experiment is launched online on [Pavlovia](pavlovia.org) using PsychoPy version 2023.2.3 in *JavaScript*. Participants are recruited using [Prolific](https://www.prolific.com) with the same procedure.

Specifically, two versions of the free recall experiment are launched. They only differ in the instruction of the recall: one asks participants to recall "**in any order as they remembered**" (`any_order/`) and the other asks participants to recall "**in the order of the original story, starting from the beginning**" (`original_order/`).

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

## Regression

Regression analysis between the behavioral data and the prediction error measures.

**Cross-validation** is implemented for the five main stories to calculate the correlation between the predicted values based on the prediction error measures and the actual button press data. Multiple window sizes are considered for the prediction error measures to comprehensively assess their predictability. Both local (`cross_validation.py`) and server-optimized (`cross_validation_server.py`) implementations are available with parallel processing support.

**Null test** is implemented by matching the prediction error measures with button press data from incompatible stories. Cross validation is executed for each round that consists of the null space. T-test is used to compare the correlation coefficients between the null and the actual data for each prediction error measure.

**Advanced regression methods** include Lasso, Ridge, and standard linear regression with configurable regularization parameters and drift correction options.

## Semantics

Components of the project that are related to processing the semantics of the texts, including the analyses of the narratives and the responses from the free recall experiment.

**Preliminary** (`Preliminary/`) contains initial exploratory analyses of the free recall data:

- Demographic data analysis (`demographic_data.py`)
- First recall analysis (`first_recall.py`)
- Lag analysis for memory performance (`lag_analysis.py`)
- Recency and primacy effects testing (`recency_primacy_test.py`)

**Topic Model** (`topic_model/`) provides topic modeling analysis:

- Core topic modeling implementation (`topic_model.py`)
- Model optimization and parameter tuning (`model_optimization.py`)
- Subject event recall analysis (`subject_event_recall.py`)
- Visualization of topic modeling results (`topic_model_visualization.py`)

**Memory Regression** (`memory_regression/`) includes regression analyses between memory performance and semantic features (prediction error measures):

- Theme-based regression analysis (`theme_regression.py`)
- Topic-based regression analysis (`topic_regression.py`)

Further analyses of the responses from the free recall experiment will also be included in this directory.

---

## About

The project is developed in Computational Memory Lab at Wesleyan University.

### Authors

- Jared (Yuxing) Yao
- Tina (Tian) Han
- Youssef Ezzyat, PhD

## References

- Kumar, M., Goldstein, A., Michelmann, S., Zacks, J. M., Hasson, U., & Norman, K. A. (2023). Bayesian surprise predicts human event segmentation in story listening. Cognitive science, 47(10), e13343.
- Heusser, A. C., Fitzpatrick, P. C., & Manning, J. R. (2021). Geometric models reveal behavioural and neural signatures of transforming experiences into memories. Nature Human Behaviour, 1–15.
