import itertools

import numpy as np
import pandas as pd
from scipy import signal

from eeg.config import EEG_SAMPLE_RATE, EEG_WINDOW

FEATURE_VERSION = "2"

ELECTRODES = [
    "Fp1",
    "F3",
    "C3",
    "P3",
    "F7",
    "T3",
    "T5",
    "O1",
    "Fz",
    "Cz",
    "Pz",
    "Fp2",
    "F4",
    "C4",
    "P4",
    "F8",
    "T4",
    "T6",
    "O2",
]

CHAINS = {
    "LL": ["Fp1", "F7", "T3", "T5", "O1"],
    "LP": ["Fp1", "F3", "C3", "P3", "O1"],
    "RL": ["Fp2", "F8", "T4", "T6", "O2"],
    "RP": ["Fp2", "F4", "C4", "P4", "O2"],
    "C": ["Fz", "Cz", "Pz"],
}
BIPOLAR = [(a, b) for chain in CHAINS.values() for a, b in itertools.pairwise(chain)]
DERIVATIONS = [f"{a}-{b}" for a, b in BIPOLAR]

BANDS = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 50),
}

LEFT, RIGHT = list(range(8)), list(range(8, 16))
COHERENCE_PAIRS = list(zip(LEFT, RIGHT)) + [
    (i, i + 4) for i in (0, 1, 2, 3, 8, 9, 10, 11)
]

_A = [ELECTRODES.index(a) for a, _ in BIPOLAR]
_B = [ELECTRODES.index(b) for _, b in BIPOLAR]
_FILTER = np.vstack(
    [
        signal.butter(4, [0.5, 50], btype="bandpass", fs=EEG_SAMPLE_RATE, output="sos"),
        signal.tf2sos(*signal.iirnotch(60, 30, fs=EEG_SAMPLE_RATE)),
    ]
)
_NPERSEG = 2 * EEG_SAMPLE_RATE
_CENTER = slice(
    (EEG_WINDOW - 10 * EEG_SAMPLE_RATE) // 2, (EEG_WINDOW + 10 * EEG_SAMPLE_RATE) // 2
)
_EPS = 1e-6
_CHUNK = 64


def _names() -> list[str]:
    bands = list(BANDS)
    names = [f"logpow_{d}_{b}" for d in DERIVATIONS for b in bands]
    names += [f"relpow_{d}_{b}" for d in DERIVATIONS for b in bands]
    names += [
        f"asym_{DERIVATIONS[l]}_{DERIVATIONS[r]}_{b}"
        for l, r in zip(LEFT, RIGHT)
        for b in bands
    ]
    names += [
        f"ratio_{d}_{r}"
        for d in DERIVATIONS
        for r in ("theta_alpha", "delta_alpha", "slow_fast")
    ]
    names += [
        f"coh_{DERIVATIONS[i]}_{DERIVATIONS[j]}_{b}"
        for i, j in COHERENCE_PAIRS
        for b in bands
    ]
    names += [f"center_logpow_{d}_{b}" for d in DERIVATIONS for b in bands]
    names += [f"center_relpow_{d}_{b}" for d in DERIVATIONS for b in bands]
    return names


FEATURE_NAMES = _names()


def clean(recording: pd.DataFrame) -> np.ndarray:
    raw = np.nan_to_num(recording[ELECTRODES].to_numpy(np.float64)).T
    return signal.sosfiltfilt(_FILTER, raw[_A] - raw[_B], axis=-1).astype(np.float32)


def _per_band(freqs: np.ndarray, spectrum: np.ndarray, reducer) -> np.ndarray:
    return np.stack(
        [
            reducer(spectrum[..., (freqs >= lo) & (freqs < hi)])
            for lo, hi in BANDS.values()
        ],
        axis=-1,
    )


def _band_power(windows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    freqs, psd = signal.welch(windows, fs=EEG_SAMPLE_RATE, nperseg=_NPERSEG, axis=-1)
    power = _per_band(freqs, psd, lambda p: p.sum(-1) * freqs[1])
    return power, np.log(power + _EPS), power / (power.sum(-1, keepdims=True) + _EPS)


def window_features(windows: np.ndarray) -> np.ndarray:
    power, log_power, relative = _band_power(windows)
    _, center_log_power, center_relative = _band_power(windows[..., _CENTER])
    asymmetry = log_power[:, LEFT] - log_power[:, RIGHT]
    delta, theta, alpha, beta, _ = np.moveaxis(power, -1, 0)
    ratios = np.log(
        np.stack(
            [
                theta / (alpha + _EPS),
                delta / (alpha + _EPS),
                (delta + theta) / (alpha + beta + _EPS),
            ],
            axis=-1,
        )
        + _EPS
    )
    i, j = zip(*COHERENCE_PAIRS)
    with np.errstate(invalid="ignore", divide="ignore"):
        cfreqs, coh = signal.coherence(
            windows[:, i], windows[:, j], fs=EEG_SAMPLE_RATE, nperseg=_NPERSEG, axis=-1
        )
    coherence = _per_band(cfreqs, np.nan_to_num(coh), lambda c: c.mean(-1))
    parts = (
        log_power,
        relative,
        asymmetry,
        ratios,
        coherence,
        center_log_power,
        center_relative,
    )
    return np.concatenate([p.reshape(len(windows), -1) for p in parts], axis=1).astype(
        np.float32
    )


def recording_features(recording: pd.DataFrame, offsets_seconds) -> np.ndarray:
    x = clean(recording)
    starts = (np.asarray(offsets_seconds, dtype=float) * EEG_SAMPLE_RATE).astype(int)
    if len(starts) and (starts.min() < 0 or starts.max() + EEG_WINDOW > x.shape[1]):
        raise ValueError(f"a window falls outside the {x.shape[1]}-sample recording")
    chunks = [
        np.stack([x[:, s : s + EEG_WINDOW] for s in starts[k : k + _CHUNK]])
        for k in range(0, len(starts), _CHUNK)
    ]
    return (
        np.concatenate([window_features(c) for c in chunks])
        if chunks
        else np.empty((0, len(FEATURE_NAMES)), np.float32)
    )
