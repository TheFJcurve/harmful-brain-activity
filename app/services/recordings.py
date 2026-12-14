from uuid import UUID, uuid4

import numpy as np

from app import config
from app.services.base import Repository
from app.services.errors import Conflict, NotFound
from app.services.storage import signals
from eeg.config import EEG_SAMPLE_RATE
from eeg.dataset import CLASSES


class Recordings(Repository):
    def create(self, user_id: int, signal: np.ndarray) -> UUID:
        recording_id = uuid4()
        signals.save(recording_id, signal)
        self.execute(
            "INSERT INTO recordings (id, user_id, duration_s) VALUES (%s, %s, %s)",
            recording_id, user_id, signal.shape[1] / EEG_SAMPLE_RATE,
        )  # fmt: skip
        return recording_id

    def get(self, user_id: int, recording_id: UUID) -> dict:
        row = self.one(
            """SELECT id, status, error, duration_s, model_version, created_at, updated_at
               FROM recordings WHERE id = %s AND user_id = %s""",
            recording_id, user_id,
        )  # fmt: skip
        if row is None:
            raise NotFound("recording not found")
        return row

    def for_user(self, user_id: int) -> list[dict]:
        return self.all(
            "SELECT id, status, duration_s, created_at FROM recordings WHERE user_id = %s ORDER BY created_at DESC LIMIT 200",
            user_id,
        )

    def active(self, user_id: int) -> int:
        return self.count(
            "SELECT 1 FROM recordings WHERE user_id = %s AND status IN ('queued', 'running')",
            user_id,
        )

    def predictions(self, user_id: int, recording_id: UUID) -> dict:
        recording = self.get(user_id, recording_id)
        if recording["status"] != "completed":
            raise Conflict(f"recording is {recording['status']}")
        version = recording["model_version"]
        rows = self.all(
            """SELECT window_start_s, probabilities FROM predictions
               WHERE recording_id = %s AND model_version = %s ORDER BY window_start_s""",
            recording_id, version,
        )  # fmt: skip
        windows = [
            {
                "window_start_s": r["window_start_s"],
                **dict(zip(CLASSES, r["probabilities"])),
            }
            for r in rows
        ]
        return {"model_version": version, "windows": windows}

    def delete(self, user_id: int, recording_id: UUID) -> None:
        if not self.erase("id = %s AND user_id = %s", recording_id, user_id):
            raise NotFound("recording not found")

    def purge_expired(self) -> None:
        self.erase(
            "created_at < now() - make_interval(days => %s)", config.RETENTION_DAYS
        )

    def erase(self, where: str, *params) -> int:
        ids = [
            r["id"]
            for r in self.all(f"SELECT id FROM recordings WHERE {where}", *params)
        ]
        signals.delete_many(ids)
        self.execute("DELETE FROM recordings WHERE id = ANY(%s)", ids)
        return len(ids)
