import io

import numpy as np
import pandas as pd
import pytest
from test_features import recording

from app import ingest
from app.ingest import InvalidUpload, parse_upload
from eeg.config import EEG_SAMPLE_RATE
from eeg.features import ELECTRODES

RNG = np.random.default_rng(0)


def parquet(df: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    df.to_parquet(buffer)
    return buffer.getvalue()


def noise(seconds: int) -> pd.DataFrame:
    return recording(seconds, lambda i, e, t: RNG.normal(scale=30, size=t.size)).astype("float32")


def edf(
    x: np.ndarray,
    labels: list[str],
    rate: int,
    unit: str = "uV",
    reserved: str = "EDF+C",
    span: float = 3200,
) -> bytes:
    ns, n_records = len(labels), x.shape[1] // rate
    pmin, pmax, dmin, dmax = -span, span, -32768, 32767
    cell = lambda value, width: str(value).ljust(width)[:width].encode("ascii")
    header = b"".join(
        [
            cell(0, 8),
            cell("X X X X", 80),
            cell("Startdate X X X X", 80),
            cell("01.01.26", 8),
            cell("00.00.00", 8),
            cell(256 * (ns + 1), 8),
            cell(reserved, 44),
            cell(n_records, 8),
            cell(1, 8),
            cell(ns, 4),
        ]
    )
    for values, width in [
        (labels, 16),
        ([""] * ns, 80),
        ([unit] * ns, 8),
        ([pmin] * ns, 8),
        ([pmax] * ns, 8),
        ([dmin] * ns, 8),
        ([dmax] * ns, 8),
        ([""] * ns, 80),
        ([rate] * ns, 8),
        ([""] * ns, 32),
    ]:
        header += b"".join(cell(v, width) for v in values)
    digital = np.round((x - pmin) / (pmax - pmin) * (dmax - dmin) + dmin).clip(dmin, dmax).astype("<i2")
    return header + digital[:, : n_records * rate].reshape(ns, n_records, rate).transpose(1, 0, 2).tobytes()


EDF_LABELS = [f"EEG {e.upper()}-REF" for e in ELECTRODES]


def test_parquet_becomes_19_channels_at_200hz():
    df = noise(60)
    x = parse_upload(parquet(df))
    assert x.shape == (19, 60 * EEG_SAMPLE_RATE) and x.dtype == np.float32
    np.testing.assert_array_equal(x, df[ELECTRODES].to_numpy().T)


def sine(rate: int, amplitude: float = 50.0) -> np.ndarray:
    t = np.arange(60 * rate) / rate
    return np.tile(amplitude * np.sin(2 * np.pi * 10 * t), (19, 1))


def test_edf_is_read_scaled_and_resampled():
    out = parse_upload(edf(sine(256), EDF_LABELS, 256))
    assert out.shape == (19, 60 * EEG_SAMPLE_RATE)
    away_from_resampling_edges = slice(200, -200)
    np.testing.assert_allclose(
        out[:, away_from_resampling_edges],
        sine(EEG_SAMPLE_RATE)[:, away_from_resampling_edges],
        atol=1.0,
    )


def test_edf_in_millivolts_and_10_10_names():
    labels = [{"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}.get(e, e) for e in ELECTRODES]
    out = parse_upload(edf(sine(200, 0.05), labels, 200, unit="mV", span=3.2))
    np.testing.assert_allclose(out, sine(200), atol=0.2)


@pytest.mark.parametrize(
    "data, message",
    [
        (
            b"hello world, not EEG at all",
            "Parquet recording in the Kaggle layout or an EDF",
        ),
        (b"PAR1 garbage PAR1", "not a readable Parquet"),
        (parquet(noise(60).drop(columns=["Cz"])), "missing EEG channels: Cz"),
        (parquet(noise(60).assign(Fp1="x")), "must be numeric"),
        (parquet(noise(30)), "at least 50 s"),
        (parquet(noise(60).assign(O2=np.nan)), "mostly missing: O2"),
        (parquet(noise(60).assign(Pz=np.inf)), "infinite"),
        (parquet(noise(60) * 1e5), "microvolts"),
        (parquet(noise(60) * 0), "flat"),
        (
            edf(RNG.normal(size=(19, 60 * 200)), EDF_LABELS, 200, reserved="EDF+D"),
            "discontinuous",
        ),
        (
            edf(RNG.normal(size=(19, 60 * 200)), EDF_LABELS, 200)[:-10],
            "size does not match",
        ),
        (edf(RNG.normal(size=(19, 60 * 50)), EDF_LABELS, 50), "at least 100 Hz"),
        (
            edf(RNG.normal(size=(19, 60 * 200)), EDF_LABELS, 200, unit="degC"),
            "uV, mV or V",
        ),
        (
            edf(RNG.normal(size=(18, 60 * 200)), EDF_LABELS[:18], 200),
            "missing EEG channels: O2",
        ),
        (b"0       " + b"x" * 300, "header is malformed"),
    ],
)
def test_invalid_uploads_are_rejected_with_a_reason(data, message):
    with pytest.raises(InvalidUpload, match=message):
        parse_upload(data)


def test_length_is_checked_before_decompressing(monkeypatch):
    monkeypatch.setattr(ingest.UploadFormat, "MAX_SECONDS", 55)
    monkeypatch.setattr(
        ingest.pq.ParquetFile,
        "read",
        lambda *a, **k: pytest.fail("decoded a too-long file"),
    )
    with pytest.raises(InvalidUpload, match="at most"):
        parse_upload(parquet(noise(60)))
