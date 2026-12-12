# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

An entry for the Kaggle competition [HMS – Harmful Brain Activity Classification](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification). It predicts the distribution of expert votes over 6 classes (seizure, LPD, GPD, LRDA, GRDA, other) for 50-second EEG windows. The model is a Keras network trained on FFT magnitudes of the EEG.

## Commands

```bash
./make [-r]                 # venv + requirements + download/extract data into data/ (-r deletes the zip)
python main.py              # train on TRAIN_ROWS rows of train.csv, then predict the first test EEG
pytest                      # tests (synthetic data, no download needed)
pytest test_data_setup.py::test_get_input_data   # single test
tensorboard --logdir logs   # training runs are logged to logs/run_<timestamp>
cd EEG_Research && ./convert-jupyter.sh   # re-execute EEG_Research.ipynb and export it to PDF
```

- `make` is a **bash script**, not a Makefile. Run it as `./make`; bare `make` invokes GNU make and fails. It skips the download once `data/.complete` exists, so after extracting the data by hand, `touch data/.complete`.
- Use Python 3.9–3.12 (`tensorflow~=2.18.0`). The system `python` here is 3.14. `make` prefers `python3.12` and refuses a venv on any other version.
- Kaggle credentials live in `~/.kaggle/access_token` or `~/.kaggle/kaggle.json`. The kaggle package needs `six` but doesn't declare it, so `six` is in `requirements.txt`. For a uv tool install, use `uv tool install kaggle --with six`.

## Architecture

Three modules, wired together in `main.py`'s `__main__` block:

1. `config.py` holds paths resolved from the repo root (`data/`, `logs/`) and the window constants: `EEG_WINDOW` = 200 Hz × 50 s = 10000 samples.
2. `data_setup.py` builds the data pipeline:
   - `eeg_window(eeg_df, offset_seconds)` slices one labelled window as `(20 channels, 10000)` float32 and zeroes NaNs. The recordings contain NaNs. If the window runs past the end of the recording, it raises an error.
   - `eeg_features(window)` computes per-channel `|rfft|`, shape `(20, 5001)`. This is the model's input.
   - `get_input_data(n)` groups train rows by `eeg_id`, so each parquet file is read once even though many rows share a recording. It returns the features and the `VOTE_COLS` votes normalised so each row sums to 1.
3. `main.py` builds a Flatten → Dense/Dropout stack with a 6-way softmax, trained with KL-divergence loss (the competition metric) and a 20 % validation split. EarlyStopping and ReduceLROnPlateau watch `val_loss`. Training and prediction share `eeg_window` + `eeg_features`, so the features always match. Each test recording is exactly one 50 s window.

Spectrograms (`train_spectrograms/`, `test_spectrograms/`) are downloaded but not used yet. `EEG_Research/` is an exploratory notebook with its own sample parquet files, and the training pipeline doesn't depend on it.
