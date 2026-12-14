import base64
import functools
import io
import secrets
import warnings
from uuid import UUID

import boto3
import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from app import config
from eeg.config import EEG_SAMPLE_RATE
from eeg.features import ELECTRODES


class ObjectStore:
    BATCH = 1000

    def __init__(self, bucket: str):
        self.bucket = bucket

    @staticmethod
    @functools.cache
    def client():
        return boto3.client(
            "s3",
            endpoint_url=config.S3_ENDPOINT,
            aws_access_key_id=config.S3_ACCESS_KEY,
            aws_secret_access_key=config.S3_SECRET_KEY,
        )

    def ensure_bucket(self) -> None:
        try:
            self.client().head_bucket(Bucket=self.bucket)
        except self.client().exceptions.ClientError:
            self.client().create_bucket(Bucket=self.bucket)

    def put(self, key: UUID, data: bytes) -> None:
        self.client().put_object(Bucket=self.bucket, Key=str(key), Body=data)

    def get(self, key: UUID) -> bytes:
        return self.client().get_object(Bucket=self.bucket, Key=str(key))["Body"].read()

    def delete_many(self, keys: list[UUID]) -> None:
        for start in range(0, len(keys), self.BATCH):
            objects = [{"Key": str(k)} for k in keys[start : start + self.BATCH]]
            self.client().delete_objects(
                Bucket=self.bucket, Delete={"Objects": objects, "Quiet": True}
            )


class EncryptedStore(ObjectStore):
    NONCE_BYTES = 12

    @staticmethod
    def cipher() -> AESGCM:
        if not config.DATA_KEY:
            raise RuntimeError("DATA_KEY is not set")
        return AESGCM(base64.b64decode(config.DATA_KEY))

    def encrypt(self, key: UUID, plaintext: bytes) -> bytes:
        nonce = secrets.token_bytes(self.NONCE_BYTES)
        return nonce + self.cipher().encrypt(nonce, plaintext, str(key).encode())

    def decrypt(self, key: UUID, blob: bytes) -> bytes:
        ciphertext = memoryview(blob)[self.NONCE_BYTES :]
        return self.cipher().decrypt(
            blob[: self.NONCE_BYTES], ciphertext, str(key).encode()
        )

    def put(self, key: UUID, data: bytes) -> None:
        super().put(key, self.encrypt(key, data))

    def get(self, key: UUID) -> bytes:
        return self.decrypt(key, super().get(key))


class SignalStore(EncryptedStore):
    def __init__(self):
        super().__init__(config.UPLOAD_BUCKET)

    def save(self, recording_id: UUID, signal: np.ndarray) -> None:
        buffer = io.BytesIO()
        np.save(buffer, signal, allow_pickle=False)
        self.put(recording_id, buffer.getbuffer())

    def load(self, recording_id: UUID) -> np.ndarray:
        return np.load(io.BytesIO(self.get(recording_id)), allow_pickle=False)

    @functools.lru_cache(maxsize=1)
    def recently_viewed(self, recording_id: UUID) -> np.ndarray:
        return self.load(recording_id)

    def view(
        self, recording_id: UUID, start_s: float, end_s: float, points: int
    ) -> dict:
        return self.downsample(
            self.recently_viewed(recording_id), start_s, end_s, points
        )

    @staticmethod
    def downsample(
        signal: np.ndarray, start_s: float, end_s: float, points: int
    ) -> dict:
        seconds = signal.shape[1] / EEG_SAMPLE_RATE
        first, last = (np.clip([start_s, end_s], 0, seconds) * EEG_SAMPLE_RATE).astype(
            int
        )
        x = signal[:, first:last]
        step_s = 1 / EEG_SAMPLE_RATE
        bucket = -(-x.shape[1] // max(points // 2, 1))
        if bucket > 1:
            buckets = x[:, : x.shape[1] // bucket * bucket].reshape(len(x), -1, bucket)
            with warnings.catch_warnings(action="ignore"):
                x = np.stack([np.nanmin(buckets, 2), np.nanmax(buckets, 2)], 2).reshape(
                    len(x), -1
                )
            step_s = bucket / 2 / EEG_SAMPLE_RATE
        data = np.round(x, 1).astype(object)
        data[np.isnan(x)] = None
        return {
            "start_s": first / EEG_SAMPLE_RATE,
            "step_s": step_s,
            "channels": ELECTRODES,
            "data": data.tolist(),
        }


signals = SignalStore()
