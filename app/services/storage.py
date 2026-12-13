"""S3 client and encryption of stored recordings."""

import base64
import functools
import secrets
from uuid import UUID

import boto3
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from app import config


@functools.cache
def s3():
    return boto3.client(
        "s3",
        endpoint_url=config.S3_ENDPOINT,
        aws_access_key_id=config.S3_ACCESS_KEY,
        aws_secret_access_key=config.S3_SECRET_KEY,
    )


def ensure_bucket(name: str) -> None:
    try:
        s3().head_bucket(Bucket=name)
    except s3().exceptions.ClientError:
        s3().create_bucket(Bucket=name)


def _aes() -> AESGCM:
    if not config.DATA_KEY:
        raise RuntimeError("DATA_KEY is not set")
    return AESGCM(base64.b64decode(config.DATA_KEY))


def encrypt(recording_id: UUID, plaintext: bytes) -> bytes:
    nonce = secrets.token_bytes(12)
    return nonce + _aes().encrypt(nonce, plaintext, str(recording_id).encode())


def decrypt(recording_id: UUID, blob: bytes) -> bytes:
    return _aes().decrypt(blob[:12], blob[12:], str(recording_id).encode())
