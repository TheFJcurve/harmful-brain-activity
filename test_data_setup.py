import numpy as np
import pandas as pd
import pytest

import data_setup
from config import EEG_SAMPLE_RATE, EEG_WINDOW


def recording(seconds: int) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    eeg = pd.DataFrame(rng.normal(size=(seconds * EEG_SAMPLE_RATE, 20)))
    eeg.iloc[3, 2] = np.nan
    return eeg


def test_window_shape_offset_and_nans():
    eeg = recording(60)
    window = data_setup.eeg_window(eeg, offset_seconds=2)
    assert window.shape == (20, EEG_WINDOW)
    assert window[0, 0] == np.float32(eeg.iloc[2 * EEG_SAMPLE_RATE, 0])
    assert not np.isnan(data_setup.eeg_window(eeg)).any()


def test_window_past_end_raises():
    with pytest.raises(ValueError):
        data_setup.eeg_window(recording(60), offset_seconds=20)


def test_features_shape():
    assert data_setup.eeg_features(data_setup.eeg_window(recording(50))).shape == (20, EEG_WINDOW // 2 + 1)


def test_get_input_data(tmp_path, monkeypatch):
    for eeg_id in (1, 2):
        recording(60).to_parquet(tmp_path / f'{eeg_id}.parquet')
    train = pd.DataFrame({'eeg_id': [2, 1, 2], 'eeg_label_offset_seconds': [0, 4, 10]})
    train[data_setup.VOTE_COLS] = [[3, 1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 2], [1, 1, 1, 1, 0, 0]]
    train.to_csv(tmp_path / 'train.csv', index=False)
    monkeypatch.setattr(data_setup, 'TRAIN_CSV', tmp_path / 'train.csv')
    monkeypatch.setattr(data_setup, 'TRAIN_EEGS', tmp_path)

    x, y = data_setup.get_input_data(3)

    assert x.shape == (3, 20, EEG_WINDOW // 2 + 1)
    expected_row_1 = data_setup.eeg_features(data_setup.eeg_window(pd.read_parquet(tmp_path / '1.parquet'), 4))
    np.testing.assert_allclose(x[1], expected_row_1)
    np.testing.assert_allclose(y.sum(axis=1), 1)
    np.testing.assert_allclose(y[0], [0.75, 0.25, 0, 0, 0, 0])
