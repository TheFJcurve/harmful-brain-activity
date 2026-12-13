import io
from fractions import Fraction

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import signal

from eeg.config import EEG_SAMPLE_RATE, EEG_WINDOW
from eeg.features import ELECTRODES

MAX_SECONDS = 4 * 3600
MIN_SAMPLE_RATE = 100
MAX_NAN_FRACTION = 0.75
MAX_MEDIAN_UV = 1e5
_ALIASES = {
    "T7": "T3",
    "T8": "T4",
    "P7": "T5",
    "P8": "T6",
}
_TO_UV = {"UV": 1.0, "MV": 1e3, "V": 1e6}


class InvalidUpload(Exception):
    """The file is not an acceptable recording. The message is shown to the uploader."""


def parse_upload(data: bytes) -> np.ndarray:
    if data[:4] == b"PAR1" and data[-4:] == b"PAR1":
        x = _parquet(data)
    elif data[:8] == b"0       ":
        x = _edf(data)
    else:
        raise InvalidUpload(
            "the file must be a Parquet recording in the Kaggle layout or an EDF recording"
        )
    return _validate(x)


def _check_length(samples: int, sample_rate: float = EEG_SAMPLE_RATE) -> None:
    seconds = samples / sample_rate
    if seconds < EEG_WINDOW / EEG_SAMPLE_RATE:
        raise InvalidUpload(
            f"the recording is {seconds:.1f} s long; at least 50 s is needed"
        )
    if seconds > MAX_SECONDS:
        raise InvalidUpload(
            f"the recording is {seconds / 3600:.1f} h long; at most {MAX_SECONDS // 3600} h is accepted"
        )


def _parquet(data: bytes) -> np.ndarray:
    try:
        file = pq.ParquetFile(io.BytesIO(data))
        schema = file.schema_arrow
    except Exception as e:
        raise InvalidUpload("not a readable Parquet file") from e
    missing = [e for e in ELECTRODES if schema.get_field_index(e) < 0]
    if missing:
        raise InvalidUpload(f"missing EEG channels: {', '.join(missing)}")
    if not all(
        pa.types.is_floating(t) or pa.types.is_integer(t)
        for t in (schema.field(e).type for e in ELECTRODES)
    ):
        raise InvalidUpload("EEG channels must be numeric")
    _check_length(file.metadata.num_rows)
    try:
        table = file.read(columns=ELECTRODES)
    except Exception as e:
        raise InvalidUpload("the Parquet data is corrupt") from e
    return np.stack(
        [
            table.column(e).to_numpy(zero_copy_only=False).astype(np.float32)
            for e in ELECTRODES
        ]
    )


def _edf(data: bytes) -> np.ndarray:
    try:
        text = lambda raw: raw.decode("ascii").strip()
        header_bytes, n_records = int(text(data[184:192])), int(text(data[236:244]))
        record_s, ns = float(text(data[244:252])), int(text(data[252:256]))
        if not (
            0 < ns <= 512
            and header_bytes == 256 * (ns + 1) <= len(data)
            and n_records > 0
            and 0 < record_s <= 60
        ):
            raise ValueError
        if text(data[192:236]).startswith("EDF+D"):
            raise InvalidUpload("discontinuous EDF+ recordings are not supported")
        fields, pos = [], 256
        for width in (16, 80, 8, 8, 8, 8, 8, 80, 8, 32):
            fields.append(
                [text(data[pos + i * width : pos + (i + 1) * width]) for i in range(ns)]
            )
            pos += ns * width
        labels, _, units, pmin, pmax, dmin, dmax, _, per_record, _ = fields
        pmin, pmax, dmin, dmax = (np.array(v, float) for v in (pmin, pmax, dmin, dmax))
        per_record = np.array(per_record, int)
    except (UnicodeDecodeError, ValueError) as e:
        raise InvalidUpload("the EDF header is malformed") from e
    if (per_record <= 0).any() or len(data) != header_bytes + n_records * int(
        per_record.sum()
    ) * 2:
        raise InvalidUpload("the EDF file size does not match its header")
    _check_length(round(n_records * record_s * EEG_SAMPLE_RATE))

    def name(label: str) -> str:
        bare = label.upper().removeprefix("EEG").strip().split("-")[0].strip()
        return _ALIASES.get(bare, bare)

    index = {}
    for i, label in enumerate(labels):
        index.setdefault(name(label), i)
    missing = [e for e in ELECTRODES if e.upper() not in index]
    if missing:
        raise InvalidUpload(f"missing EEG channels: {', '.join(missing)}")
    chosen = [index[e.upper()] for e in ELECTRODES]
    rates = {per_record[i] / record_s for i in chosen}
    if len(rates) != 1:
        raise InvalidUpload("all EEG channels must share one sample rate")
    sample_rate = rates.pop()
    if sample_rate < MIN_SAMPLE_RATE:
        raise InvalidUpload(
            f"the sample rate is {sample_rate:g} Hz; at least {MIN_SAMPLE_RATE} Hz is needed"
        )
    scale = [
        _TO_UV.get(units[i].upper().replace("µ", "U").replace("μ", "U")) for i in chosen
    ]
    if None in scale:
        raise InvalidUpload("EEG channels must be in uV, mV or V")
    if any(dmax[i] <= dmin[i] or pmax[i] == pmin[i] for i in chosen):
        raise InvalidUpload("the EDF header has an invalid signal range")

    records = np.frombuffer(data, "<i2", offset=header_bytes).reshape(n_records, -1)
    starts = np.concatenate([[0], np.cumsum(per_record)])
    x = np.empty((len(ELECTRODES), n_records * per_record[chosen[0]]), np.float32)
    for row, (i, to_uv) in enumerate(zip(chosen, scale)):
        digital = records[:, starts[i] : starts[i + 1]].reshape(-1).astype(np.float32)
        x[row] = (
            (digital - dmin[i]) * (pmax[i] - pmin[i]) / (dmax[i] - dmin[i]) + pmin[i]
        ) * to_uv
    if sample_rate != EEG_SAMPLE_RATE:
        ratio = (Fraction(EEG_SAMPLE_RATE) / Fraction(sample_rate)).limit_denominator(
            1000
        )
        x = signal.resample_poly(x, ratio.numerator, ratio.denominator, axis=1).astype(
            np.float32
        )
    return x


def _validate(x: np.ndarray) -> np.ndarray:
    if np.isinf(x).any():
        raise InvalidUpload("the recording contains infinite values")
    missing = [
        e for e, f in zip(ELECTRODES, np.isnan(x).mean(axis=1)) if f > MAX_NAN_FRACTION
    ]
    if missing:
        raise InvalidUpload(f"these channels are mostly missing: {', '.join(missing)}")
    if not (np.nanstd(x, axis=1) > 0).any():
        raise InvalidUpload("every channel is flat")
    if (np.nanmedian(np.abs(x), axis=1) > MAX_MEDIAN_UV).any():
        raise InvalidUpload(
            "the amplitudes are implausibly large; values must be in microvolts"
        )
    return x
