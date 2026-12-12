"""Business logic shared by the API routes and the Celery tasks. Every function takes an open connection."""

import functools
import hashlib
import hmac
import io
import ipaddress
import json
import logging
import secrets
import socket
import time
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import boto3
import httpx
import mlflow
import numpy as np
import pandas as pd
import psycopg

from app import config
from app.db import connection
from eeg.config import EEG_SAMPLE_RATE, EEG_WINDOW
from eeg.dataset import CLASSES
from eeg.features import ELECTRODES, FEATURE_NAMES, FEATURE_VERSION, recording_features

log = logging.getLogger(__name__)

STRIDE_SECONDS = 10
# A job takes seconds; one still "running" after this is assumed dead and may be claimed again.
_ABANDONED = "(status = 'running' AND updated_at < now() - interval '10 minutes')"
EVENTS = ("recording.completed", "recording.failed")
RETRY_DELAYS = (60, 300, 1800, 7200, 43200)  # seconds before attempts 2..6, then give up


class ProcessingError(Exception):
    """A problem with a recording that its owner should see, e.g. a file that isn't EEG."""


# --- API keys -----------------------------------------------------------------


def create_api_key(db: psycopg.Connection, email: str) -> str:
    """Create the user if needed and return a new key. Only its hash is stored, so this is the only copy."""
    prefix, secret = secrets.token_hex(4), secrets.token_urlsafe(32)
    with db.transaction():
        user_id = db.execute(
            "INSERT INTO users (email) VALUES (%s) ON CONFLICT (email) DO UPDATE SET email = EXCLUDED.email RETURNING id",
            (email,),
        ).fetchone()["id"]
        db.execute(
            "INSERT INTO api_keys (prefix, user_id, secret_sha256) VALUES (%s, %s, %s)",
            (prefix, user_id, hashlib.sha256(secret.encode()).digest()),
        )
    return f"eeg_{prefix}_{secret}"


def revoke_api_key(db: psycopg.Connection, prefix: str) -> bool:
    with db.transaction():
        return db.execute(
            "UPDATE api_keys SET revoked_at = now() WHERE prefix = %s AND revoked_at IS NULL", (prefix,)
        ).rowcount == 1


def user_for_key(db: psycopg.Connection, key: str) -> int | None:
    parts = key.split("_", 2)
    if len(parts) != 3 or parts[0] != "eeg":
        return None
    row = db.execute(
        "SELECT user_id, secret_sha256 FROM api_keys WHERE prefix = %s AND revoked_at IS NULL", (parts[1],)
    ).fetchone()
    if row and hmac.compare_digest(row["secret_sha256"], hashlib.sha256(parts[2].encode()).digest()):
        return row["user_id"]
    return None


# --- Recordings ---------------------------------------------------------------


@functools.cache
def _s3():
    return boto3.client(
        "s3", endpoint_url=config.S3_ENDPOINT,
        aws_access_key_id=config.S3_ACCESS_KEY, aws_secret_access_key=config.S3_SECRET_KEY,
    )  # fmt: skip


def ensure_bucket(name: str) -> None:
    try:
        _s3().head_bucket(Bucket=name)
    except _s3().exceptions.ClientError:
        _s3().create_bucket(Bucket=name)


def create_recording(user_id: int, filename: str, file) -> UUID:
    """Upload first, then insert the row, so no DB connection is held during a slow upload.
    shortcut: if the insert fails the object is orphaned in S3; the Slice 3 retention rule removes it."""
    recording_id = uuid4()
    _s3().upload_fileobj(file, config.UPLOAD_BUCKET, str(recording_id))
    with connection() as db:
        db.execute(
            "INSERT INTO recordings (id, user_id, filename) VALUES (%s, %s, %s)", (recording_id, user_id, filename)
        )
    return recording_id


def get_recording(db: psycopg.Connection, user_id: int, recording_id: UUID) -> dict | None:
    return db.execute(
        """SELECT id, filename, status, error, duration_s, model_version, created_at, updated_at
           FROM recordings WHERE id = %s AND user_id = %s""",
        (recording_id, user_id),
    ).fetchone()


def get_predictions(db: psycopg.Connection, recording_id: UUID, model_version: str) -> list[dict]:
    rows = db.execute(
        """SELECT window_start_s, probabilities FROM predictions
           WHERE recording_id = %s AND model_version = %s ORDER BY window_start_s""",
        (recording_id, model_version),
    ).fetchall()
    return [{"window_start_s": r["window_start_s"], **dict(zip(CLASSES, r["probabilities"]))} for r in rows]


def window_starts(n_samples: int) -> np.ndarray:
    """Start (s) of every 50 s window at a 10 s stride that fits in the recording."""
    return np.arange(0, n_samples - EEG_WINDOW + 1, STRIDE_SECONDS * EEG_SAMPLE_RATE) // EEG_SAMPLE_RATE


def _read_upload(recording_id: UUID) -> pd.DataFrame:
    body = _s3().get_object(Bucket=config.UPLOAD_BUCKET, Key=str(recording_id))["Body"].read()
    try:
        recording = pd.read_parquet(io.BytesIO(body))
    except Exception as e:
        raise ProcessingError(f"not a readable parquet file: {e}") from e
    missing = [e for e in ELECTRODES if e not in recording.columns]
    if missing:
        raise ProcessingError(f"missing EEG channels: {', '.join(missing)}")
    if len(recording) < EEG_WINDOW:
        raise ProcessingError(f"recording is {len(recording) / EEG_SAMPLE_RATE:.1f} s; at least 50 s is needed")
    return recording


def featurize(db: psycopg.Connection, recording_id: UUID) -> tuple[np.ndarray, np.ndarray]:
    """Window starts and features. Features are stored too, so a new model can re-score without re-featurizing."""
    recording = _read_upload(recording_id)
    starts = window_starts(len(recording))
    features = recording_features(recording, starts)
    with db.transaction():
        db.execute(
            "UPDATE recordings SET duration_s = %s WHERE id = %s", (len(recording) / EEG_SAMPLE_RATE, recording_id)
        )
        db.cursor().executemany(
            """INSERT INTO features (recording_id, feature_version, window_start_s, vals)
               VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING""",
            [(recording_id, FEATURE_VERSION, int(s), row.tolist()) for s, row in zip(starts, features)],
        )
    return starts, features


@functools.cache
def _model(version: str):
    return mlflow.lightgbm.load_model(f"models:/{config.MODEL_NAME}/{version}")


def production_model() -> tuple[str, object]:
    """The model currently under the production alias. Looked up per job, so promoting a version needs no restart."""
    client = mlflow.MlflowClient()
    try:
        mv = client.get_model_version_by_alias(config.MODEL_NAME, config.MODEL_ALIAS)
    except mlflow.exceptions.MlflowException as e:
        if e.error_code not in ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"):
            raise  # MLflow is down: let the task fail so the recording stays queued and is retried
        raise ProcessingError(f"no model is marked @{config.MODEL_ALIAS} yet") from e
    if client.get_run(mv.run_id).data.params.get("feature_version") != FEATURE_VERSION:
        raise ProcessingError(f"model version {mv.version} was trained on different features")
    return mv.version, _model(mv.version)


def score(db: psycopg.Connection, recording_id: UUID, version: str, model, starts: np.ndarray, features: np.ndarray) -> None:
    probabilities = model.predict(pd.DataFrame(features, columns=FEATURE_NAMES))
    with db.transaction():
        db.cursor().executemany(
            """INSERT INTO predictions (recording_id, model_version, window_start_s, probabilities)
               VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING""",
            [(recording_id, version, int(s), p.tolist()) for s, p in zip(starts, probabilities)],
        )
        db.execute("UPDATE recordings SET model_version = %s WHERE id = %s", (version, recording_id))


def _finish(db: psycopg.Connection, recording_id: UUID, error: str | None) -> None:
    """Record the outcome and queue webhooks in one transaction. Only the first finisher wins, so no duplicates."""
    status = "failed" if error else "completed"
    with db.transaction():
        row = db.execute(
            """UPDATE recordings SET status = %s, error = %s, updated_at = now()
               WHERE id = %s AND status = 'running' RETURNING user_id""",
            (status, error, recording_id),
        ).fetchone()
        if row is None:
            return
        event = f"recording.{status}"
        payload = {"event": event, "recording_id": str(recording_id), "status": status, "error": error}
        db.execute(
            """INSERT INTO webhook_deliveries (webhook_id, payload)
               SELECT id, %s FROM webhooks WHERE user_id = %s AND %s = ANY (events)""",
            (json.dumps(payload), row["user_id"], event),
        )


def process_recording(db: psycopg.Connection, recording_id: UUID) -> None:
    """Featurize and score one recording. Safe to run twice: a duplicate task finds it claimed and does nothing."""
    try:
        version, model = production_model()  # before the claim: if MLflow is down the row stays queued
        error = None
    except ProcessingError as e:
        error = str(e)
    with db.transaction():
        claimed = db.execute(
            f"""UPDATE recordings SET status = 'running', updated_at = now()
                WHERE id = %s AND (status = 'queued' OR {_ABANDONED}) RETURNING id""",
            (recording_id,),
        ).fetchone()
    if not claimed:
        return
    if error is None:
        try:
            score(db, recording_id, version, model, *featurize(db, recording_id))
        except ProcessingError as e:
            error = str(e)
        except Exception:
            log.exception("recording failed unexpectedly", extra={"recording_id": recording_id})
            error = "internal error while processing the recording"
    log.info("recording %s", "failed: " + error if error else "completed", extra={"recording_id": recording_id})
    _finish(db, recording_id, error)


def requeue_stuck(db: psycopg.Connection) -> list[UUID]:
    """Recordings whose message was lost: queued for 2+ minutes, or running but abandoned (e.g. the DB dropped
    mid-job). Re-sending is harmless: a duplicate finds the row already claimed. Queued rows are returned once per
    2 min; abandoned rows keep their old updated_at, since that is what lets the next claim take them."""
    with db.transaction():
        rows = db.execute(
            f"""UPDATE recordings SET updated_at = CASE status WHEN 'queued' THEN now() ELSE updated_at END
                WHERE (status = 'queued' AND updated_at < now() - interval '2 minutes') OR {_ABANDONED}
                RETURNING id"""
        ).fetchall()
    return [r["id"] for r in rows]


# --- Webhooks -----------------------------------------------------------------


def check_webhook_url(url: str) -> str | None:
    """Reject URLs the worker must not call: non-HTTP schemes and, unless allowed for development, private addresses.
    Returns the checked IP to connect to (None in development), so DNS can't change between check and send."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("webhook URL must be http:// or https:// with a host")
    if config.WEBHOOK_ALLOW_PRIVATE:
        return None
    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(parts.hostname, parts.port or 443)}
    except socket.gaierror as e:
        raise ValueError(f"cannot resolve {parts.hostname}") from e
    if any(not ipaddress.ip_address(a.split("%")[0]).is_global for a in addresses):
        raise ValueError("webhook URL must point to a public address")
    return min(addresses)


def create_webhook(db: psycopg.Connection, user_id: int, url: str, events: list[str]) -> dict:
    check_webhook_url(url)
    with db.transaction():
        return db.execute(
            "INSERT INTO webhooks (user_id, url, secret, events) VALUES (%s, %s, %s, %s) RETURNING id, url, events, secret",
            (user_id, url, f"whsec_{secrets.token_urlsafe(32)}", events),
        ).fetchone()


def list_webhooks(db: psycopg.Connection, user_id: int) -> list[dict]:
    return db.execute(
        "SELECT id, url, events, created_at FROM webhooks WHERE user_id = %s ORDER BY created_at", (user_id,)
    ).fetchall()


def delete_webhook(db: psycopg.Connection, user_id: int, webhook_id: UUID) -> bool:
    with db.transaction():
        return db.execute("DELETE FROM webhooks WHERE id = %s AND user_id = %s", (webhook_id, user_id)).rowcount == 1


def sign(secret: str, timestamp: int, body: bytes) -> str:
    """The X-EEG-Signature header value. Receivers recompute it to check the request came from us."""
    digest = hmac.new(secret.encode(), f"{timestamp}.".encode() + body, hashlib.sha256).hexdigest()
    return f"t={timestamp},v1={digest}"


def _send(url: str, secret: str, payload: dict) -> str | None:
    """POST one delivery. Returns an error message, or None on a 2xx answer."""
    try:
        ip = check_webhook_url(url)
        body = json.dumps(payload).encode()
        headers = {"Content-Type": "application/json", "X-EEG-Signature": sign(secret, int(time.time()), body)}
        extensions = {}
        if ip:  # connect to the checked IP; keep the name for the Host header and TLS (SNI + certificate check)
            parts = urlsplit(url)
            port = f":{parts.port}" if parts.port else ""
            headers["Host"] = parts.hostname + port
            extensions["sni_hostname"] = parts.hostname
            url = parts._replace(netloc=(f"[{ip}]" if ":" in ip else ip) + port).geturl()
        with httpx.Client(timeout=10) as client:
            response = client.post(url, content=body, headers=headers, extensions=extensions)
    except Exception as e:  # any failure counts as an attempt; a crash here would block the queue on this row
        return str(e) or type(e).__name__
    return None if response.is_success else f"HTTP {response.status_code}"


def deliver_due(db: psycopg.Connection) -> None:
    """Send every pending delivery that is due. Rows are locked while sent, so parallel runs never double-send."""
    while True:
        with db.transaction():
            row = db.execute(
                """SELECT d.id, d.payload, d.attempts, w.url, w.secret
                   FROM webhook_deliveries d JOIN webhooks w ON w.id = d.webhook_id
                   WHERE d.status = 'pending' AND d.next_attempt_at <= now()
                   ORDER BY d.id LIMIT 1 FOR UPDATE OF d SKIP LOCKED"""
            ).fetchone()
            if row is None:
                return
            error = _send(row["url"], row["secret"], row["payload"])
            attempts = row["attempts"] + 1
            status = "delivered" if error is None else "failed" if attempts > len(RETRY_DELAYS) else "pending"
            delay = RETRY_DELAYS[attempts - 1] if status == "pending" else 0
            db.execute(
                """UPDATE webhook_deliveries SET status = %s, attempts = %s, last_error = %s,
                   next_attempt_at = now() + make_interval(secs => %s) WHERE id = %s""",
                (status, attempts, error, delay, row["id"]),
            )
            log.info("webhook %s", status, extra={"delivery_id": row["id"]})
