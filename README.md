# Harmful Brain Activity

An entry for the Kaggle competition [HMS – Harmful Brain Activity Classification](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification). It classifies 50-second EEG windows into six classes: seizure, LPD, GPD, LRDA, GRDA, and other. The model is a Keras network trained on Fourier-transformed EEG signals.

## Requirements

- **Python 3.9–3.12.** TensorFlow 2.18 doesn't support newer versions.
- A Kaggle account. You must have accepted the competition rules on the [competition page](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/rules).

## Setup

### 1. Kaggle API token

1. On Kaggle, go to **Settings → API** and create a new token.
2. Save it where the Kaggle CLI looks for it:
   - New-style token: save the token string to `~/.kaggle/access_token`.
   - Legacy `kaggle.json`: `mkdir -p ~/.kaggle && mv kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json`.

### 2. Environment and data

The quick way:

```bash
./make        # or ./make -r to delete the zip after extracting
```

`make` is a bash script, not a Makefile, so run it as `./make`. It does the following:

- Creates a `venv/` with `python3.12` if one exists, falling back to `python3.11`, then `python3`. Set `PYTHON=/path/to/python` to choose another interpreter. If a `.venv/` already exists, it uses that instead.
- Installs `requirements.txt`.
- Downloads the competition data and extracts it into `data/`. Once extraction finishes, it writes `data/.complete`, and later runs skip the download. If you extract the data by hand, run `touch data/.complete`.
- Stops with a message if the venv uses an unsupported Python version. Delete the venv and run again.

The manual way:

```bash
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
kaggle competitions download -c hms-harmful-brain-activity-classification
unzip hms-harmful-brain-activity-classification.zip -d data
```

> If you run the Kaggle CLI as a uv tool and see `ModuleNotFoundError: No module named 'six'`, reinstall it with `uv tool install kaggle --with six --force`.

## Running

```bash
source venv/bin/activate
python main.py
```

This loads the first `TRAIN_ROWS` rows of `train.csv` (set in `config.py`), trains the model, and prints the predicted class probabilities for the first test EEG. Training runs are logged for TensorBoard:

```bash
tensorboard --logdir logs
```

Run the tests with `pytest`. They use synthetic data, so no download is needed.

## Project layout

| File | Purpose |
|---|---|
| `config.py` | Data paths and window constants (200 Hz, 50 s windows) |
| `data_setup.py` | EEG windowing, FFT-magnitude features, and training data loading |
| `main.py` | Model definition, training, and prediction |
| `test_data_setup.py` | Tests for the data pipeline |
| `EEG_Research/` | Exploratory notebook with sample data and reference images |

## EEG_Research notebook

To re-execute `EEG_Research.ipynb` and export it to PDF:

```bash
cd EEG_Research
./convert-jupyter.sh
```

This requires `jupyter nbconvert` and a LaTeX install for PDF export.
