import numpy as np
import pandas as pd
from scipy.fft import rfft

from config import EEG_SAMPLE_RATE, EEG_WINDOW, TRAIN_CSV, TRAIN_EEGS

VOTE_COLS = [
    "seizure_vote",
    "lpd_vote",
    "gpd_vote",
    "lrda_vote",
    "grda_vote",
    "other_vote",
]


def eeg_window(eeg: pd.DataFrame, offset_seconds: float = 0) -> np.ndarray:
    start = int(offset_seconds * EEG_SAMPLE_RATE)
    window = eeg.iloc[start : start + EEG_WINDOW].to_numpy(dtype=np.float32)
    if len(window) != EEG_WINDOW:
        raise ValueError(
            f"window at {offset_seconds}s runs past the end of a {len(eeg)}-sample recording"
        )
    return np.nan_to_num(window).T


def eeg_features(window: np.ndarray) -> np.ndarray:
    return np.abs(rfft(window, axis=-1)).astype(np.float32)


def get_input_data(n_rows: int) -> tuple[np.ndarray, np.ndarray]:
    train = pd.read_csv(TRAIN_CSV).iloc[:n_rows]

    features = [None] * len(train)
    for eeg_id, rows in train.groupby("eeg_id"):
        eeg = pd.read_parquet(TRAIN_EEGS / f"{eeg_id}.parquet")
        for i, offset in zip(rows.index, rows["eeg_label_offset_seconds"]):
            features[i] = eeg_features(eeg_window(eeg, offset))

    votes = train[VOTE_COLS].to_numpy(dtype=np.float32)
    return np.stack(features), votes / votes.sum(axis=1, keepdims=True)
