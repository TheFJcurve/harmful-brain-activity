import numpy as np
import pandas as pd
import pytest

from eeg.config import EEG_SAMPLE_RATE, EEG_WINDOW
from eeg.features import (
    CHAINS,
    DERIVATIONS,
    ELECTRODES,
    FEATURE_NAMES,
    recording_features,
)

# Right-hemisphere electrode -> its left mirror, from the montage itself.
LEFT_OF = dict(zip(CHAINS["RL"] + CHAINS["RP"], CHAINS["LL"] + CHAINS["LP"]))


def recording(seconds: int, make) -> pd.DataFrame:
    t = np.arange(seconds * EEG_SAMPLE_RATE) / EEG_SAMPLE_RATE
    return pd.DataFrame(
        {e: make(i, e, t) for i, e in enumerate(ELECTRODES)} | {"EKG": np.zeros_like(t)}
    )


def features(rec: pd.DataFrame, offsets=(0,)) -> pd.DataFrame:
    return pd.DataFrame(recording_features(rec, offsets), columns=FEATURE_NAMES)


def test_shape_matches_names():
    rng = np.random.default_rng(0)
    f = features(
        recording(70, lambda i, e, t: rng.normal(size=t.size)), offsets=(0, 10, 20)
    )
    assert f.shape == (3, len(FEATURE_NAMES))
    assert len(set(FEATURE_NAMES)) == len(FEATURE_NAMES)
    assert np.isfinite(f.to_numpy()).all()


def test_10hz_sine_lands_in_alpha():
    # Different amplitude per electrode, so every bipolar derivation still carries the 10 Hz sine.
    f = features(
        recording(50, lambda i, e, t: (1 + i) * 20 * np.sin(2 * np.pi * 10 * t))
    )
    for d in DERIVATIONS:
        assert f[f"relpow_{d}_alpha"].item() > 0.95


def test_mirrored_hemispheres_have_no_asymmetry():
    rng = np.random.default_rng(1)
    noise = {e: rng.normal(scale=30, size=50 * EEG_SAMPLE_RATE) for e in ELECTRODES}
    rec = recording(50, lambda i, e, t: noise[LEFT_OF.get(e, e)])
    f = features(rec)
    asym = f.filter(like="asym_").to_numpy()
    assert np.abs(asym).max() < 1e-4
    homologous = [c for c in f.columns if c.startswith("coh_Fp1-F7_Fp2-F8")]
    assert np.allclose(f[homologous].to_numpy(), 1, atol=1e-4)


def test_nan_samples_are_tolerated():
    rng = np.random.default_rng(2)
    rec = recording(50, lambda i, e, t: rng.normal(size=t.size))
    rec.iloc[100:300, 3] = np.nan
    assert np.isfinite(recording_features(rec, (0,))).all()


def test_window_past_end_raises():
    rec = recording(55, lambda i, e, t: np.sin(t))
    with pytest.raises(ValueError):
        recording_features(rec, (10,))
    assert recording_features(rec, (5,)).shape == (1, len(FEATURE_NAMES))
    assert EEG_WINDOW == 10_000


def test_flat_recording_gives_finite_features():
    # Identical electrodes make every bipolar derivation exactly zero.
    assert np.isfinite(
        recording_features(recording(50, lambda i, e, t: np.sin(t)), (0,))
    ).all()
