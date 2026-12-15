from datetime import timedelta
from uuid import UUID, uuid4

import numpy as np
from sqlalchemy import ColumnElement, delete, func, select

from app import config
from app.models import Prediction, Recording
from app.services.base import FIRST_PAGE, Pagination, Repository
from app.services.errors import Conflict, NotFound
from app.services.storage import signals
from eeg.config import EEG_SAMPLE_RATE
from eeg.dataset import CLASSES

PROCESSING = ("queued", "running")


class Recordings(Repository):
    def create(self, user_id: int, signal: np.ndarray, label: str | None = None) -> Recording:
        recording_id = uuid4()
        signals.save(recording_id, signal)
        recording = Recording(
            id=recording_id,
            user_id=user_id,
            label=label,
            duration_s=signal.shape[1] / EEG_SAMPLE_RATE,
        )
        self.db.add(recording)
        self.db.flush()
        return recording

    def get(self, user_id: int, recording_id: UUID) -> Recording:
        recording = self.db.get(Recording, recording_id)
        if recording is None or recording.user_id != user_id:
            raise NotFound("recording not found")
        return recording

    def for_user(self, user_id: int, pagination: Pagination = FIRST_PAGE) -> dict:
        query = select(Recording).where(Recording.user_id == user_id).order_by(Recording.created_at.desc())
        return self.page(query, pagination)

    def rename(self, user_id: int, recording_id: UUID, label: str | None) -> Recording:
        recording = self.get(user_id, recording_id)
        recording.label = label
        return recording

    def active(self, user_id: int) -> int:
        return self.db.scalar(
            select(func.count()).where(Recording.user_id == user_id, Recording.status.in_(PROCESSING))
        )

    def predictions(self, user_id: int, recording_id: UUID, pagination: Pagination = FIRST_PAGE) -> dict:
        recording = self.get(user_id, recording_id)
        if recording.status != "completed":
            raise Conflict(f"recording is {recording.status}")
        query = (
            select(Prediction)
            .where(
                Prediction.recording_id == recording_id,
                Prediction.model_version == recording.model_version,
            )
            .order_by(Prediction.window_start_s)
        )
        page = self.page(query, pagination)
        page["items"] = [
            {"window_start_s": p.window_start_s, **dict(zip(CLASSES, p.probabilities))} for p in page["items"]
        ]
        return {"model_version": recording.model_version, **page}

    def delete(self, user_id: int, recording_id: UUID) -> None:
        if not self.erase(Recording.id == recording_id, Recording.user_id == user_id):
            raise NotFound("recording not found")

    def purge_expired(self) -> None:
        self.erase(Recording.created_at < func.now() - timedelta(days=config.RETENTION_DAYS))

    def erase(self, *where: ColumnElement[bool]) -> int:
        ids = self.db.scalars(select(Recording.id).where(*where)).all()
        signals.delete_many(ids)
        self.db.execute(delete(Recording).where(Recording.id.in_(ids)))
        return len(ids)
