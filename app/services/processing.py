import functools
import logging
from datetime import timedelta
from uuid import UUID

import mlflow
import numpy as np
import pandas as pd
from sqlalchemy import ColumnElement, and_, case, func, or_, update
from sqlalchemy.dialects.postgresql import insert

from app import config
from app.models import Feature, Prediction, Recording
from app.services.base import Repository
from app.services.errors import ProcessingError
from app.services.storage import signals
from app.services.webhooks import WebhookOutbox
from eeg.config import EEG_SAMPLE_RATE, EEG_WINDOW
from eeg.dataset import CLASSES
from eeg.features import ELECTRODES, FEATURE_NAMES, FEATURE_VERSION, recording_features

log = logging.getLogger(__name__)


def abandoned() -> ColumnElement[bool]:
    return and_(
        Recording.status == "running",
        Recording.updated_at < func.now() - timedelta(minutes=10),
    )


class ModelRegistry:
    MISSING = ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE")

    @staticmethod
    @functools.cache
    def load(version: str):
        return mlflow.pyfunc.load_model(f"models:/{config.MODEL_NAME}/{version}")

    def production(self) -> tuple[str, object]:
        client = mlflow.MlflowClient()
        try:
            version = client.get_model_version_by_alias(config.MODEL_NAME, config.MODEL_ALIAS)
        except mlflow.exceptions.MlflowException as e:
            if e.error_code not in self.MISSING:
                raise
            raise ProcessingError(f"no model is marked @{config.MODEL_ALIAS} yet") from e
        if client.get_run(version.run_id).data.params.get("feature_version") != FEATURE_VERSION:
            raise ProcessingError(f"model version {version.version} was trained on different features")
        return version.version, self.load(version.version)


class RecordingProcessor(Repository):
    STRIDE_SECONDS = 10
    registry = ModelRegistry()

    @classmethod
    def window_starts(cls, n_samples: int) -> np.ndarray:
        last_start_sample = n_samples - EEG_WINDOW
        stride_samples = cls.STRIDE_SECONDS * EEG_SAMPLE_RATE
        start_samples = np.arange(0, last_start_sample + 1, stride_samples)
        return start_samples // EEG_SAMPLE_RATE

    def process(self, recording_id: UUID) -> bool:
        try:
            version, model = self.registry.production()
        except ProcessingError as e:
            return self.claim(recording_id) and self.finish(recording_id, str(e))
        if not self.claim(recording_id):
            return False
        return self.finish(recording_id, self.run(recording_id, version, model))

    def claim(self, recording_id: UUID) -> bool:
        claimable = or_(Recording.status == "queued", abandoned())
        claim = (
            update(Recording)
            .where(Recording.id == recording_id, claimable)
            .values(status="running", updated_at=func.now())
            .execution_options(synchronize_session=False)
        )
        claimed = self.db.execute(claim).rowcount == 1
        self.db.commit()
        return claimed

    def run(self, recording_id: UUID, version: str, model) -> str | None:
        try:
            starts, features = self.featurize(recording_id)
            self.score(recording_id, version, model, starts, features)
        except ProcessingError as e:
            return str(e)
        except Exception:
            log.exception("recording failed unexpectedly", extra={"recording_id": recording_id})
            return "internal error while processing the recording"
        return None

    def featurize(self, recording_id: UUID) -> tuple[np.ndarray, np.ndarray]:
        recording = pd.DataFrame(signals.load(recording_id).T, columns=ELECTRODES)
        starts = self.window_starts(len(recording))
        features = recording_features(recording, starts)
        rows = [
            {
                "recording_id": recording_id,
                "feature_version": FEATURE_VERSION,
                "window_start_s": int(start),
                "vals": values.tolist(),
            }
            for start, values in zip(starts, features)
        ]
        self.db.execute(insert(Feature).on_conflict_do_nothing(), rows)
        self.db.commit()
        return starts, features

    def score(
        self,
        recording_id: UUID,
        version: str,
        model,
        starts: np.ndarray,
        features: np.ndarray,
    ) -> None:
        probabilities = np.asarray(model.predict(pd.DataFrame(features, columns=FEATURE_NAMES)))
        rows = [
            {
                "recording_id": recording_id,
                "model_version": version,
                "window_start_s": int(start),
                "probabilities": p.tolist(),
            }
            for start, p in zip(starts, probabilities)
        ]
        self.db.execute(insert(Prediction).on_conflict_do_nothing(), rows)
        highest_probability_per_class = probabilities.max(axis=0)
        top_class_index = int(highest_probability_per_class.argmax())
        recording = self.db.get(Recording, recording_id)
        recording.model_version = version
        recording.top_class = CLASSES[top_class_index]
        recording.top_confidence = float(highest_probability_per_class[top_class_index])
        self.db.commit()

    def finish(self, recording_id: UUID, error: str | None) -> bool:
        status = "failed" if error else "completed"
        log.info(
            "recording %s",
            f"failed: {error}" if error else "completed",
            extra={"recording_id": recording_id},
        )
        mark_finished = (
            update(Recording)
            .where(Recording.id == recording_id, Recording.status == "running")
            .values(status=status, error=error, updated_at=func.now())
            .returning(Recording.user_id)
            .execution_options(synchronize_session=False)
        )
        user_id = self.db.scalar(mark_finished)
        if user_id is None:
            return False
        payload = {"recording_id": str(recording_id), "status": status, "error": error}
        webhooks_queued = WebhookOutbox(self.db).enqueue(user_id, f"recording.{status}", payload)
        self.db.commit()
        return webhooks_queued > 0

    def requeue_stuck(self) -> list[UUID]:
        queued_but_never_picked_up = and_(
            Recording.status == "queued",
            Recording.updated_at < func.now() - timedelta(minutes=2),
        )
        refresh_queued_timestamp = case((Recording.status == "queued", func.now()), else_=Recording.updated_at)
        requeue = (
            update(Recording)
            .where(or_(queued_but_never_picked_up, abandoned()))
            .values(updated_at=refresh_queued_timestamp)
            .returning(Recording.id)
            .execution_options(synchronize_session=False)
        )
        stuck_ids = self.db.scalars(requeue).all()
        self.db.commit()
        return stuck_ids
