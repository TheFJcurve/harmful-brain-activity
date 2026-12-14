import io
from abc import ABC, abstractmethod
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import signal

from app.services.errors import InvalidUpload
from eeg.config import EEG_SAMPLE_RATE, EEG_SECONDS
from eeg.features import ELECTRODES


class UploadFormat(ABC):
    MIN_SECONDS = EEG_SECONDS
    MAX_SECONDS = 4 * 3600
    MAX_NAN_FRACTION = 0.75
    MAX_MEDIAN_UV = 1e5

    @abstractmethod
    def matches(self, data: bytes) -> bool: ...

    @abstractmethod
    def read(self, data: bytes) -> np.ndarray: ...

    def parse(self, data: bytes) -> np.ndarray:
        return self.validate(self.read(data))

    def check_length(self, samples: int) -> None:
        seconds = samples / EEG_SAMPLE_RATE
        if seconds < self.MIN_SECONDS:
            raise InvalidUpload(
                f"the recording is {seconds:.1f} s long; at least {self.MIN_SECONDS:g} s is needed"
            )
        if seconds > self.MAX_SECONDS:
            raise InvalidUpload(
                f"the recording is {seconds / 3600:.1f} h long; at most {self.MAX_SECONDS // 3600} h is accepted"
            )

    @staticmethod
    def require_channels(available) -> None:
        missing = [e for e in ELECTRODES if e not in available]
        if missing:
            raise InvalidUpload(f"missing EEG channels: {', '.join(missing)}")

    def validate(self, x: np.ndarray) -> np.ndarray:
        if np.isinf(x).any():
            raise InvalidUpload("the recording contains infinite values")
        sparse = [
            e
            for e, f in zip(ELECTRODES, np.isnan(x).mean(axis=1))
            if f > self.MAX_NAN_FRACTION
        ]
        if sparse:
            raise InvalidUpload(
                f"these channels are mostly missing: {', '.join(sparse)}"
            )
        if not (np.nanstd(x, axis=1) > 0).any():
            raise InvalidUpload("every channel is flat")
        if (np.nanmedian(np.abs(x), axis=1) > self.MAX_MEDIAN_UV).any():
            raise InvalidUpload(
                "the amplitudes are implausibly large; values must be in microvolts"
            )
        return x


class ParquetFormat(UploadFormat):
    MAGIC = b"PAR1"

    def matches(self, data: bytes) -> bool:
        return data[:4] == self.MAGIC and data[-4:] == self.MAGIC

    def read(self, data: bytes) -> np.ndarray:
        try:
            file = pq.ParquetFile(io.BytesIO(data))
            schema = file.schema_arrow
        except Exception as e:
            raise InvalidUpload("not a readable Parquet file") from e
        self.require_channels(schema.names)
        types = (schema.field(e).type for e in ELECTRODES)
        if not all(pa.types.is_floating(t) or pa.types.is_integer(t) for t in types):
            raise InvalidUpload("EEG channels must be numeric")
        self.check_length(file.metadata.num_rows)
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


@dataclass
class EdfHeader:
    header_bytes: int
    records: int
    record_s: float
    variant: str
    labels: list[str]
    units: list[str]
    physical: np.ndarray
    digital: np.ndarray
    per_record: np.ndarray

    FIELD_WIDTHS = (16, 80, 8, 8, 8, 8, 8, 80, 8, 32)

    @classmethod
    def parse(cls, data: bytes) -> "EdfHeader":
        def text(start: int, end: int) -> str:
            return data[start:end].decode("ascii").strip()

        signals, header_bytes, records, record_s = (
            int(text(252, 256)),
            int(text(184, 192)),
            int(text(236, 244)),
            float(text(244, 252)),
        )
        if not (
            0 < signals <= 512 and header_bytes == 256 * (signals + 1) <= len(data)
        ):
            raise ValueError
        if records <= 0 or not 0 < record_s <= 60:
            raise ValueError
        fields, pos = [], 256
        for width in cls.FIELD_WIDTHS:
            fields.append(
                [text(pos + i * width, pos + (i + 1) * width) for i in range(signals)]
            )
            pos += signals * width
        labels, _, units, pmin, pmax, dmin, dmax, _, per_record, _ = fields
        return cls(
            header_bytes=header_bytes,
            records=records,
            record_s=record_s,
            variant=text(192, 236),
            labels=labels,
            units=units,
            physical=np.array([pmin, pmax], float),
            digital=np.array([dmin, dmax], float),
            per_record=np.array(per_record, int),
        )

    def data_bytes(self) -> int:
        return self.records * int(self.per_record.sum()) * 2

    def sample_rate(self, channel: int) -> float:
        return self.per_record[channel] / self.record_s


class EdfFormat(UploadFormat):
    MAGIC = b"0       "
    MIN_SAMPLE_RATE = 100
    ALIASES = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}
    TO_UV = {"UV": 1.0, "MV": 1e3, "V": 1e6}

    def matches(self, data: bytes) -> bool:
        return data[:8] == self.MAGIC

    def read(self, data: bytes) -> np.ndarray:
        header = self.header(data)
        channels = self.channels(header)
        rate = self.sample_rate(header, channels)
        to_uv = self.units(header, channels)
        x = self.samples(data, header, channels, to_uv)
        return self.resample(x, rate)

    def header(self, data: bytes) -> EdfHeader:
        try:
            header = EdfHeader.parse(data)
        except (UnicodeDecodeError, ValueError) as e:
            raise InvalidUpload("the EDF header is malformed") from e
        if header.variant.startswith("EDF+D"):
            raise InvalidUpload("discontinuous EDF+ recordings are not supported")
        if (header.per_record <= 0).any() or len(
            data
        ) != header.header_bytes + header.data_bytes():
            raise InvalidUpload("the EDF file size does not match its header")
        self.check_length(round(header.records * header.record_s * EEG_SAMPLE_RATE))
        return header

    def electrode(self, label: str) -> str:
        bare = label.upper().removeprefix("EEG").strip().split("-")[0].strip()
        return self.ALIASES.get(bare, bare)

    def channels(self, header: EdfHeader) -> list[int]:
        index = {}
        for i, label in enumerate(header.labels):
            index.setdefault(self.electrode(label), i)
        self.require_channels({e for e in ELECTRODES if e.upper() in index})
        return [index[e.upper()] for e in ELECTRODES]

    def sample_rate(self, header: EdfHeader, channels: list[int]) -> float:
        rates = {header.sample_rate(i) for i in channels}
        if len(rates) != 1:
            raise InvalidUpload("all EEG channels must share one sample rate")
        rate = rates.pop()
        if rate < self.MIN_SAMPLE_RATE:
            raise InvalidUpload(
                f"the sample rate is {rate:g} Hz; at least {self.MIN_SAMPLE_RATE} Hz is needed"
            )
        return rate

    def units(self, header: EdfHeader, channels: list[int]) -> list[float]:
        scale = [
            self.TO_UV.get(header.units[i].upper().replace("µ", "U").replace("μ", "U"))
            for i in channels
        ]
        if None in scale:
            raise InvalidUpload("EEG channels must be in uV, mV or V")
        (pmin, pmax), (dmin, dmax) = header.physical, header.digital
        if any(dmax[i] <= dmin[i] or pmax[i] == pmin[i] for i in channels):
            raise InvalidUpload("the EDF header has an invalid signal range")
        return scale

    @staticmethod
    def samples(
        data: bytes, header: EdfHeader, channels: list[int], to_uv: list[float]
    ) -> np.ndarray:
        records = np.frombuffer(data, "<i2", offset=header.header_bytes).reshape(
            header.records, -1
        )
        offsets = np.concatenate([[0], np.cumsum(header.per_record)])
        (pmin, pmax), (dmin, dmax) = header.physical, header.digital
        x = np.empty(
            (len(ELECTRODES), header.records * header.per_record[channels[0]]),
            np.float32,
        )
        for row, (i, scale) in enumerate(zip(channels, to_uv)):
            digital = (
                records[:, offsets[i] : offsets[i + 1]].reshape(-1).astype(np.float32)
            )
            x[row] = (
                (digital - dmin[i]) * (pmax[i] - pmin[i]) / (dmax[i] - dmin[i])
                + pmin[i]
            ) * scale
        return x

    @staticmethod
    def resample(x: np.ndarray, rate: float) -> np.ndarray:
        if rate == EEG_SAMPLE_RATE:
            return x
        ratio = (Fraction(EEG_SAMPLE_RATE) / Fraction(rate)).limit_denominator(1000)
        return signal.resample_poly(
            x, ratio.numerator, ratio.denominator, axis=1
        ).astype(np.float32)


FORMATS: tuple[UploadFormat, ...] = (ParquetFormat(), EdfFormat())


def parse_upload(data: bytes) -> np.ndarray:
    for upload_format in FORMATS:
        if upload_format.matches(data):
            return upload_format.parse(data)
    raise InvalidUpload(
        "the file must be a Parquet recording in the Kaggle layout or an EDF recording"
    )
