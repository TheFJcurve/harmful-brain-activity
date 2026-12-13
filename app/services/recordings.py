"""Storing, reading and deleting a user's recordings."""

import io
from uuid import UUID, uuid4

import numpy as np
import psycopg

from app import config
from app.db import connection
from app.services.storage import encrypt, s3
from eeg.config import EEG_SAMPLE_RATE
from eeg.dataset import CLASSES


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
