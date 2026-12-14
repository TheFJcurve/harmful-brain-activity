import io
import warnings
from uuid import UUID, uuid4

import numpy as np
import psycopg

from app import config
from app.db import connection
from app.services.storage import decrypt, encrypt, s3
from eeg.config import EEG_SAMPLE_RATE
from eeg.dataset import CLASSES
from eeg.features import ELECTRODES


def create_recording(user_id: int, signal: np.ndarray) -> UUID:
    recording_id = uuid4()
    buffer = io.BytesIO()
    np.save(buffer, signal, allow_pickle=False)
    s3().put_object(
        Bucket=config.UPLOAD_BUCKET,
        Key=str(recording_id),
        Body=encrypt(recording_id, buffer.getvalue()),
    )
    with connection() as db:
        db.execute(
            "INSERT INTO recordings (id, user_id, duration_s) VALUES (%s, %s, %s)",
            (recording_id, user_id, signal.shape[1] / EEG_SAMPLE_RATE),
        )
    return recording_id


def load_signal(recording_id: UUID) -> np.ndarray:
    blob = (
        s3()
        .get_object(Bucket=config.UPLOAD_BUCKET, Key=str(recording_id))["Body"]
        .read()
    )
    return np.load(io.BytesIO(decrypt(recording_id, blob)), allow_pickle=False)


def signal_view(signal: np.ndarray, start_s: float, end_s: float, points: int) -> dict:
    a, b = (
        np.clip([start_s, end_s], 0, signal.shape[1] / EEG_SAMPLE_RATE)
        * EEG_SAMPLE_RATE
    ).astype(int)
    x, step_s = signal[:, a:b], 1 / EEG_SAMPLE_RATE
    bucket = -(-x.shape[1] // max(points // 2, 1))
    if bucket > 1:
        blocks = x[:, : x.shape[1] // bucket * bucket].reshape(len(x), -1, bucket)
        with warnings.catch_warnings(action="ignore"):
            x = np.stack([np.nanmin(blocks, 2), np.nanmax(blocks, 2)], 2).reshape(
                len(x), -1
            )
        step_s = bucket / 2 / EEG_SAMPLE_RATE
    data = np.round(x, 1).astype(object)
    data[np.isnan(x)] = None  # JSON has no NaN
    return {
        "start_s": a / EEG_SAMPLE_RATE,
        "step_s": step_s,
        "channels": ELECTRODES,
        "data": data.tolist(),
    }


def list_recordings(db: psycopg.Connection, user_id: int) -> list[dict]:
    return db.execute(
        """SELECT id, status, duration_s, created_at FROM recordings
           WHERE user_id = %s ORDER BY created_at DESC LIMIT 200""",
        (user_id,),
    ).fetchall()


def active_recordings(db: psycopg.Connection, user_id: int) -> int:
    return db.execute(
        "SELECT count(*) AS n FROM recordings WHERE user_id = %s AND status IN ('queued', 'running')",
        (user_id,),
    ).fetchone()["n"]


def delete_recording(db: psycopg.Connection, user_id: int, recording_id: UUID) -> bool:
    with db.transaction():
        deleted = db.execute(
            "DELETE FROM recordings WHERE id = %s AND user_id = %s",
            (recording_id, user_id),
        ).rowcount
    if deleted:
        s3().delete_object(Bucket=config.UPLOAD_BUCKET, Key=str(recording_id))
    return deleted == 1


def delete_user(db: psycopg.Connection, user_id: int) -> None:
    with db.transaction():
        rows = db.execute(
            "SELECT id FROM recordings WHERE user_id = %s", (user_id,)
        ).fetchall()
        db.execute(
            "DELETE FROM users WHERE id = %s", (user_id,)
        )  # cascades to everything else
    for row in rows:
        s3().delete_object(Bucket=config.UPLOAD_BUCKET, Key=str(row["id"]))


def purge_expired(db: psycopg.Connection) -> int:
    with db.transaction():
        rows = db.execute(
            "DELETE FROM recordings WHERE created_at < now() - make_interval(days => %s) RETURNING id",
            (config.RETENTION_DAYS,),
        ).fetchall()
    for row in rows:
        s3().delete_object(Bucket=config.UPLOAD_BUCKET, Key=str(row["id"]))
    return len(rows)


def get_recording(
    db: psycopg.Connection,
    user_id: int,
    recording_id: UUID,
) -> dict | None:
    return db.execute(
        """SELECT id, status, error, duration_s, model_version, created_at, updated_at
           FROM recordings WHERE id = %s AND user_id = %s""",
        (recording_id, user_id),
    ).fetchone()


def get_predictions(
    db: psycopg.Connection, recording_id: UUID, model_version: str
) -> list[dict]:
    rows = db.execute(
        """SELECT window_start_s, probabilities FROM predictions
           WHERE recording_id = %s AND model_version = %s ORDER BY window_start_s""",
        (recording_id, model_version),
    ).fetchall()
    return [
        {
            "window_start_s": r["window_start_s"],
            **dict(zip(CLASSES, r["probabilities"])),
        }
        for r in rows
    ]
