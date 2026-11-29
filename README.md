# GPredicT

This repository is the codebase for **Predictions Shape Event-Based Episodic Memory Organization**.

This project investigates how distinct prediction signals — prediction error and prediction uncertainty — drive human event segmentation and shape memory organization. Participants marked event boundaries while listening to narrative stimuli. GPT-2 XL was applied to the narratives to compute word-by-word measures of prediction state (surprisal, entropy, and Bayesian surprise), which were compared against behavioral segmentation patterns and later memory performance.

---

## Environment Setup

The environment is managed with [uv](https://docs.astral.sh/uv/). From the repository root, install the pinned dependencies from `uv.lock` (Python 3.11) into `.venv`:

```bash
uv sync
```

Then run scripts from the repository root with `uv run`:

```bash
uv run python path/to/script.py
```

On Linux, PyTorch is installed from the CUDA 12.6 wheel index; on macOS it comes from PyPI with MPS support.

---

## Data Availability

Participant data and derived outputs (figures, result tables, prediction measure files) are not included in this repository; see the Transparency and Openness section of the paper. Before running the analyses, set `SEG_DATA_PATH` and `ONLINE_FR_DATA_PATH` in `Constants.py` to the location of the data.

---

## Repository Structure

### Constants

`Constants.py` is a centralized configuration file containing all project-wide constants: story names, data paths, and shared parameters used across all modules.

---

### ButtonPress

Analysis and visualization of behavioral event segmentation data.

- **`Audio_Word_align/`** — aligns audio and transcripts using the Penn Forced Aligner (p2fa) to produce word-level timestamps
- **`BP_Word_align/`** — processes raw button press data and aligns event boundaries to word positions; includes peak-based boundary detection and pause detection
- **`BRPE/`** — Boundary-Related Prediction Measures analysis; characterizes prediction error measures around participant-marked event boundaries, with story-level null tests
- **`graphing/`** — visualization scripts for button press distributions, cross-story comparisons, and LME analyses

Scripts save their plots to `ButtonPress/plots`.

---

### Prediction

Runs GPT-2 XL over each narrative to extract word-by-word probability distributions over the full vocabulary (~50,000 tokens), using a sliding context window of up to 1024 tokens. Output is stored per story for downstream prediction error computation.

- `prediction_all.py` — main inference script
- `preprocess.py` — prepares story text for model input

---

### Prediction Error

Computes prediction error measures from GPT-2 probability distributions and visualizes their relationship to behavioral event boundaries.

`CalcPredMeasures.py` implements three measures:

1. **Surprisal** — negative log probability of the observed word
2. **Entropy** — Shannon entropy of the predictive distribution
3. **Bayesian Surprise** — KL divergence between consecutive word distributions

---

### Semantics

Analyses of narrative semantics and their relationship to memory performance.

- **`Preliminary/`** — exploratory memory analyses including lag, recency, and primacy effects
- **`topic_model/`** — topic-based event segmentation and per-subject recall performance computation
- **`memory_regression/`** — regression of recall performance on prediction error measures at event boundaries

---

### Revision

Additional analyses that test the robustness and extend the main findings, using the token-aligned prediction measures. One subfolder per analysis:

- **Segmentation:** BRPE null tests, pause control, Kumar et al. (2023) regression replication, HMM vs human boundaries, and boundary property analyses
- **Memory:** principal components of boundary measures and their relation to event recall, Figure 7 lag analysis variants, and serial position
- **Pieman comparison:** requires the Pieman data (not included)

---

## About

Developed in the Computational Memory Lab at Wesleyan University.

### Authors

- Yuxing Jared Yao
- Tina Tian Han
- Youssef Ezzyat, PhD

## References

- Kumar, M., Goldstein, A., Michelmann, S., Zacks, J. M., Hasson, U., & Norman, K. A. (2023). Bayesian surprise predicts human event segmentation in story listening. *Cognitive Science*, 47(10), e13343.
- Heusser, A. C., Fitzpatrick, P. C., & Manning, J. R. (2021). Geometric models reveal behavioural and neural signatures of transforming experiences into memories. *Nature Human Behaviour*, 1–15.
