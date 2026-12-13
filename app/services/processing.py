"""Featurizing and scoring a recording with the @production model."""

import functools
import io
import json
import logging
from uuid import UUID

import mlflow
import numpy as np
import pandas as pd
import psycopg

from app import config
from app.services.storage import decrypt, s3
from eeg.config import EEG_SAMPLE_RATE, EEG_WINDOW
from eeg.features import ELECTRODES, FEATURE_NAMES, FEATURE_VERSION, recording_features

log = logging.getLogger(__name__)


STRIDE_SECONDS = 10
_ABANDONED = "(status = 'running' AND updated_at < now() - interval '10 minutes')"


class ProcessingError(Exception):
    """A problem with a recording that its owner should see, e.g. no model is promoted yet."""


def window_starts(n_samples: int) -> np.ndarray:
    return (
        np.arange(0, n_samples - EEG_WINDOW + 1, STRIDE_SECONDS * EEG_SAMPLE_RATE)
        // EEG_SAMPLE_RATE
    )


def _load_signal(recording_id: UUID) -> pd.DataFrame:
    blob = (
        s3()
        .get_object(Bucket=config.UPLOAD_BUCKET, Key=str(recording_id))["Body"]
        .read()
    )
    signal = np.load(io.BytesIO(decrypt(recording_id, blob)), allow_pickle=False)
    return pd.DataFrame(signal.T, columns=ELECTRODES)


def featurize(
    db: psycopg.Connection, recording_id: UUID
) -> tuple[np.ndarray, np.ndarray]:
    recording = _load_signal(recording_id)
    starts = window_starts(len(recording))
    features = recording_features(recording, starts)
    with db.transaction():
        db.cursor().executemany(
            """INSERT INTO features (recording_id, feature_version, window_start_s, vals)
               VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING""",
            [
                (recording_id, FEATURE_VERSION, int(s), row.tolist())
                for s, row in zip(starts, features)
            ],
        )
    return starts, features


@functools.cache
def _model(version: str):
    return mlflow.lightgbm.load_model(f"models:/{config.MODEL_NAME}/{version}")


def production_model() -> tuple[str, object]:
    client = mlflow.MlflowClient()
    try:
        mv = client.get_model_version_by_alias(config.MODEL_NAME, config.MODEL_ALIAS)
    except mlflow.exceptions.MlflowException as e:
        if e.error_code not in ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"):
            raise  # MLflow is down: let the task fail so the recording stays queued and is retried
        raise ProcessingError(f"no model is marked @{config.MODEL_ALIAS} yet") from e
    if client.get_run(mv.run_id).data.params.get("feature_version") != FEATURE_VERSION:
        raise ProcessingError(
            f"model version {mv.version} was trained on different features"
        )
    return mv.version, _model(mv.version)


def score(
    db: psycopg.Connection,
    recording_id: UUID,
    version: str,
    model,
    starts: np.ndarray,
    features: np.ndarray,
) -> None:
    probabilities = model.predict(pd.DataFrame(features, columns=FEATURE_NAMES))
    with db.transaction():
        db.cursor().executemany(
            """INSERT INTO predictions (recording_id, model_version, window_start_s, probabilities)
               VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING""",
            [
                (recording_id, version, int(s), p.tolist())
                for s, p in zip(starts, probabilities)
            ],
        )
        db.execute(
            "UPDATE recordings SET model_version = %s WHERE id = %s",
            (version, recording_id),
        )


def _finish(db: psycopg.Connection, recording_id: UUID, error: str | None) -> None:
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
        payload = {
            "event": event,
            "recording_id": str(recording_id),
            "status": status,
            "error": error,
        }
        db.execute(
            """INSERT INTO webhook_deliveries (webhook_id, payload)
               SELECT id, %s FROM webhooks WHERE user_id = %s AND %s = ANY (events)""",
            (json.dumps(payload), row["user_id"], event),
        )


def process_recording(db: psycopg.Connection, recording_id: UUID) -> None:
    try:
        version, model = production_model()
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
            log.exception(
                "recording failed unexpectedly", extra={"recording_id": recording_id}
            )
            error = "internal error while processing the recording"
    log.info(
        "recording %s",
        "failed: " + error if error else "completed",
        extra={"recording_id": recording_id},
    )
    _finish(db, recording_id, error)


def requeue_stuck(db: psycopg.Connection) -> list[UUID]:
    with db.transaction():
        rows = db.execute(
            f"""UPDATE recordings SET updated_at = CASE status WHEN 'queued' THEN now() ELSE updated_at END
                WHERE (status = 'queued' AND updated_at < now() - interval '2 minutes') OR {_ABANDONED}
                RETURNING id"""
        ).fetchall()
    return [r["id"] for r in rows]
