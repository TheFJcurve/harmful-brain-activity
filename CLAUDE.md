# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

An entry for the Kaggle competition [HMS – Harmful Brain Activity Classification](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification), growing into a service. It predicts the distribution of expert votes over 6 classes (seizure, LPD, GPD, LRDA, GRDA, other) for 50-second EEG windows, from band-power features per brain region, with LightGBM.

The agreed target architecture is "Design B": FastAPI + a shared `services/` layer, Celery on Redis, Postgres + TimescaleDB, MinIO, MLflow, API keys + user logins, signed webhooks, and a React + uPlot viewer. It is built in vertical slices, and **Slice 1 (features, split, LightGBM baseline) is what exists now**. The full plan, with decisions and verification steps per slice, is at `~/.claude/plans/i-wish-to-do-iterative-codd-of-5910b396-9c92-4727-bb20-d9008b273493.md`.

## Commands

```bash
./make [-r]                          # venv + requirements + download/extract data into data/
python -m eeg.dataset                # write splits.csv (once) + data/features_v<N>.parquet
python -m eeg.train                  # train LightGBM on train, early-stop/report on val, log to MLflow
python -m eeg.train --sharpness 0    # same without confidence weighting (ablation)
python -m eeg.train --evaluate-test RUN_ID   # test KL for a run; refuses a second time
pytest                               # synthetic-data tests, no download needed
pytest tests/test_features.py::test_10hz_sine_lands_in_alpha   # single test
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

- `make` is a **bash script**, not a Makefile. Run it as `./make`. It skips the download once `data/.complete` exists, so after extracting by hand, `touch data/.complete`.
- Use the repo's `venv/` (Python 3.12). The system `python` is 3.14, and `tensorflow~=2.18.0` needs ≤ 3.12.
- `numpy` is pinned to 1.26 for TensorFlow, so `pyarrow` must stay below 20, because pyarrow 20+ needs NumPy 2.
- The kaggle package needs `six` but doesn't declare it. For a uv tool install, use `uv tool install kaggle --with six`.
- Set `MLFLOW_DISABLE_AGENT_HINT=1` to silence MLflow's startup hint.

## Architecture (Slice 1)

- `eeg/features.py` is the single feature implementation. Training uses it now, and the service's featurize task will use it later.
  - `clean()` maps the 19 electrodes to the 18-derivation double banana, then band-pass and notch filters the **whole recording once**.
  - `recording_features(recording_df, offsets_seconds)` slices 50 s windows from the cleaned signal and calls `window_features`, which is vectorised over windows.
  - Output column order is `FEATURE_NAMES` (534). This includes `center_*` band powers on the central 10 s, which is the span the experts labelled.
  - Any change to the numbers must bump `FEATURE_VERSION`, which names the feature file and is checked by `--evaluate-test`.
- `eeg/dataset.py`:
  - `make_splits` assigns each **patient** to train/val/test (70/15/15), stratified by their majority-vote class. `splits.csv` is committed and must never be regenerated.
  - `build_features` reads each `train_eegs/<eeg_id>.parquet` once, in a process pool.
  - `load(splits)` joins features with the splits.
- `eeg/train.py` handles soft labels with a hard-label objective. `expand` duplicates each row once per voted class, weighted by its vote share, so multiclass log loss equals cross-entropy against the vote distribution. `kl_divergence` is the competition metric. `dataset.confidence_weight` scales each window by e^(sharpness × min(votes,20)/20 × agreement), normalised to mean 1. It is applied to both the training set and the early-stopping validation set. The `val_kl_weighted` metric always uses the default sharpness, so runs stay comparable. The MLflow store is `sqlite:///mlflow.db`, with artifacts in `mlruns/`, both gitignored.
- The test split is read only by `--evaluate-test`. Don't use it for tuning.

`EEG_Research/` is an exploratory notebook with its own sample files. Spectrograms in `data/*_spectrograms/` are unused.
