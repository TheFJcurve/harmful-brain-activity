from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Form, Query, UploadFile
from pydantic import BaseModel, Field

from app import config, tasks
from app.api.common import DB, Paging, User, enqueue
from app.ingest import parse_upload
from app.openapi import doc
from app.schemas import Page, PredictionPage, RecordingOut
from app.services.errors import TooLarge, TooMany
from app.services.limits import limiter
from app.services.recordings import Recordings
from app.services.storage import signals

router = APIRouter()

LABEL_LENGTH = 100


def clean_label(label: str | None) -> str | None:
    return (label or "").strip() or None


class LabelIn(BaseModel):
    label: str | None = Field(default=None, max_length=LABEL_LENGTH)


class UploadAccepted(BaseModel):
    id: UUID
    status: Literal["queued"]


@router.get("/v1/recordings", **doc("list_recordings"))
def list_recordings(db: DB, user: User, paging: Paging) -> Page[RecordingOut]:
    return Recordings(db).for_user(user.user_id, paging)


@router.post("/v1/recordings", status_code=202, **doc("upload_recording"))
def upload_recording(
    db: DB,
    user: User,
    file: UploadFile,
    label: Annotated[str | None, Form(max_length=LABEL_LENGTH)] = None,
) -> UploadAccepted:
    if file.size is None or file.size > config.MAX_UPLOAD_BYTES:
        raise TooLarge(f"upload limit is {config.MAX_UPLOAD_BYTES // 2**20} MB")
    limiter.check("uploads", user.user_id, config.UPLOADS_PER_HOUR, 3600)
    limiter.check("upload-bytes", user.user_id, config.UPLOAD_BYTES_PER_DAY, 86400, file.size)
    recordings = Recordings(db)
    if recordings.active(user.user_id) >= config.MAX_ACTIVE_RECORDINGS:
        raise TooMany(f"at most {config.MAX_ACTIVE_RECORDINGS} recordings can be processing at once")
    signal = parse_upload(file.file.read())
    recording_id = recordings.create(user.user_id, signal, clean_label(label)).id
    db.commit()
    enqueue(tasks.process_recording, recording_id, "recording_id")
    return UploadAccepted(id=recording_id, status="queued")


@router.patch("/v1/recordings/{recording_id}", **doc("rename_recording"))
def rename_recording(db: DB, user: User, recording_id: UUID, body: LabelIn) -> RecordingOut:
    return Recordings(db).rename(user.user_id, recording_id, clean_label(body.label))


@router.get("/v1/recordings/{recording_id}", **doc("get_recording"))
def get_recording(db: DB, user: User, recording_id: UUID) -> RecordingOut:
    return Recordings(db).get(user.user_id, recording_id)


@router.delete("/v1/recordings/{recording_id}", status_code=204, **doc("delete_recording"))
def delete_recording(db: DB, user: User, recording_id: UUID) -> None:
    Recordings(db).delete(user.user_id, recording_id)


@router.get("/v1/recordings/{recording_id}/predictions", **doc("get_predictions"))
def get_predictions(db: DB, user: User, recording_id: UUID, paging: Paging) -> PredictionPage:
    return Recordings(db).predictions(user.user_id, recording_id, paging)


@router.get("/v1/recordings/{recording_id}/signal", **doc("get_signal"))
def get_signal(
    db: DB,
    user: User,
    recording_id: UUID,
    start_s: Annotated[float, Query(ge=0)] = 0,
    end_s: Annotated[float, Query(gt=0)] = 20,
    points: Annotated[int, Query(ge=10, le=config.MAX_SIGNAL_POINTS)] = 2000,
    montage: Literal["referential", "bipolar"] = "referential",
) -> dict:
    Recordings(db).get(user.user_id, recording_id)
    return signals.view(recording_id, start_s, end_s, points, montage)
