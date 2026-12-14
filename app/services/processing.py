import functools
import logging
from uuid import UUID

import mlflow
import numpy as np
import pandas as pd

from app import config
from app.services.base import Repository
from app.services.errors import ProcessingError
from app.services.storage import signals
from app.services.webhooks import WebhookOutbox
from eeg.config import EEG_SAMPLE_RATE, EEG_WINDOW
from eeg.features import ELECTRODES, FEATURE_NAMES, FEATURE_VERSION, recording_features

log = logging.getLogger(__name__)

ABANDONED = "(status = 'running' AND updated_at < now() - interval '10 minutes')"


class ModelRegistry:
    MISSING = ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE")

    @staticmethod
    @functools.cache
    def load(version: str):
        return mlflow.lightgbm.load_model(f"models:/{config.MODEL_NAME}/{version}")

    def production(self) -> tuple[str, object]:
        client = mlflow.MlflowClient()
        try:
            version = client.get_model_version_by_alias(
                config.MODEL_NAME, config.MODEL_ALIAS
            )
        except mlflow.exceptions.MlflowException as e:
            if e.error_code not in self.MISSING:
                raise
            raise ProcessingError(
                f"no model is marked @{config.MODEL_ALIAS} yet"
            ) from e
        if (
            client.get_run(version.run_id).data.params.get("feature_version")
            != FEATURE_VERSION
        ):
            raise ProcessingError(
                f"model version {version.version} was trained on different features"
            )
        return version.version, self.load(version.version)


class RecordingProcessor(Repository):
    STRIDE_SECONDS = 10
    registry = ModelRegistry()

    @classmethod
    def window_starts(cls, n_samples: int) -> np.ndarray:
        return (
            np.arange(
                0, n_samples - EEG_WINDOW + 1, cls.STRIDE_SECONDS * EEG_SAMPLE_RATE
            )
            // EEG_SAMPLE_RATE
        )

    def process(self, recording_id: UUID) -> bool:
        try:
            version, model = self.registry.production()
        except ProcessingError as e:
            return self.claim(recording_id) and self.finish(recording_id, str(e))
        if not self.claim(recording_id):
            return False
        return self.finish(recording_id, self.run(recording_id, version, model))

    def claim(self, recording_id: UUID) -> bool:
        with self.db.transaction():
            return bool(
                self.one(
                    f"""UPDATE recordings SET status = 'running', updated_at = now()
                        WHERE id = %s AND (status = 'queued' OR {ABANDONED}) RETURNING id""",
                    recording_id,
                )
            )

    def run(self, recording_id: UUID, version: str, model) -> str | None:
        try:
            self.score(recording_id, version, model, *self.featurize(recording_id))
        except ProcessingError as e:
            return str(e)
        except Exception:
            log.exception(
                "recording failed unexpectedly", extra={"recording_id": recording_id}
            )
            return "internal error while processing the recording"
        return None

    def featurize(self, recording_id: UUID) -> tuple[np.ndarray, np.ndarray]:
        recording = pd.DataFrame(signals.load(recording_id).T, columns=ELECTRODES)
        starts = self.window_starts(len(recording))
        features = recording_features(recording, starts)
        with self.db.transaction():
            self.db.cursor().executemany(
                """INSERT INTO features (recording_id, feature_version, window_start_s, vals)
                   VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING""",
                [
                    (recording_id, FEATURE_VERSION, int(s), row.tolist())
                    for s, row in zip(starts, features)
                ],
            )
        return starts, features

    def score(
        self,
        recording_id: UUID,
        version: str,
        model,
        starts: np.ndarray,
        features: np.ndarray,
    ) -> None:
        probabilities = model.predict(pd.DataFrame(features, columns=FEATURE_NAMES))
        with self.db.transaction():
            self.db.cursor().executemany(
                """INSERT INTO predictions (recording_id, model_version, window_start_s, probabilities)
                   VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING""",
                [
                    (recording_id, version, int(s), p.tolist())
                    for s, p in zip(starts, probabilities)
                ],
            )
            self.db.execute(
                "UPDATE recordings SET model_version = %s WHERE id = %s",
                (version, recording_id),
            )

    def finish(self, recording_id: UUID, error: str | None) -> bool:
        status = "failed" if error else "completed"
        log.info(
            "recording %s",
            f"failed: {error}" if error else "completed",
            extra={"recording_id": recording_id},
        )
        with self.db.transaction():
            row = self.one(
                """UPDATE recordings SET status = %s, error = %s, updated_at = now()
                   WHERE id = %s AND status = 'running' RETURNING user_id""",
                status, error, recording_id,
            )  # fmt: skip
            if row is None:
                return False
            payload = {
                "recording_id": str(recording_id),
                "status": status,
                "error": error,
            }
            return (
                WebhookOutbox(self.db).enqueue(
                    row["user_id"], f"recording.{status}", payload
                )
                > 0
            )

    def requeue_stuck(self) -> list[UUID]:
        with self.db.transaction():
            rows = self.all(
                f"""UPDATE recordings SET updated_at = CASE status WHEN 'queued' THEN now() ELSE updated_at END
                    WHERE (status = 'queued' AND updated_at < now() - interval '2 minutes') OR {ABANDONED}
                    RETURNING id"""
            )
        return [r["id"] for r in rows]
