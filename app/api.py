import logging
from typing import Annotated, Literal
from uuid import UUID

import psycopg
from fastapi import Depends, FastAPI, Header, HTTPException, UploadFile
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field, HttpUrl

from app import config, tasks
from app.db import connection, setup_logging
from app.ingest import InvalidUpload, parse_upload
from app.services import keys, limits, recordings, webhooks

setup_logging()
log = logging.getLogger(__name__)
app = FastAPI(title="EEG harmful brain activity")

Instrumentator(should_group_status_codes=False).instrument(app).expose(
    app, include_in_schema=False
)


def _db():
    with connection() as db:
        yield db


DB = Annotated[psycopg.Connection, Depends(_db)]


def _limit(name: str, who: object, limit: int, window_s: int, amount: int = 1) -> None:
    if retry_after := limits.over_limit(name, who, limit, window_s, amount):
        raise HTTPException(
            429,
            f"rate limit reached ({name})",
            headers={"Retry-After": str(retry_after)},
        )


def _user(x_api_key: Annotated[str, Header()] = "") -> int:
    with connection() as db:
        user_id = keys.user_for_key(db, x_api_key)

    if user_id is None:
        raise HTTPException(401, "missing, invalid or expired X-API-Key")

    _limit("key", x_api_key.split("_")[1], config.REQUESTS_PER_MINUTE_PER_KEY, 60)
    _limit("user", user_id, config.REQUESTS_PER_MINUTE_PER_USER, 60)
    return user_id


User = Annotated[int, Depends(_user)]


def _own_recording(db: psycopg.Connection, user_id: int, recording_id: UUID) -> dict:
    recording = recordings.get_recording(db, user_id, recording_id)
    if recording is None:
        raise HTTPException(404, "recording not found")
    return recording


@app.get("/healthz", include_in_schema=False)
def healthz() -> dict:
    return {"ok": True}


@app.post("/v1/recordings", status_code=202)
def upload_recording(user_id: User, file: UploadFile) -> dict:
    if file.size is None or file.size > config.MAX_UPLOAD_BYTES:
        raise HTTPException(
            413, f"upload limit is {config.MAX_UPLOAD_BYTES // 2**20} MB"
        )

    _limit("uploads", user_id, config.UPLOADS_PER_HOUR, 3600)
    _limit("upload-bytes", user_id, config.UPLOAD_BYTES_PER_DAY, 86400, file.size)

    with connection() as db:
        if recordings.active_recordings(db, user_id) >= config.MAX_ACTIVE_RECORDINGS:
            raise HTTPException(
                429,
                f"at most {config.MAX_ACTIVE_RECORDINGS} recordings can be processing at once",
            )

    try:
        signal = parse_upload(file.file.read())
    except InvalidUpload as e:
        raise HTTPException(422, str(e)) from e

    recording_id = recordings.create_recording(user_id, signal)

    try:
        tasks.process_recording.delay(str(recording_id))
    except Exception:
        log.exception(
            "could not enqueue; the requeue job will pick it up",
            extra={"recording_id": recording_id},
        )

    return {"id": recording_id, "status": "queued"}


@app.get("/v1/recordings/{recording_id}")
def get_recording(db: DB, user_id: User, recording_id: UUID) -> dict:
    return _own_recording(db, user_id, recording_id)


@app.delete("/v1/recordings/{recording_id}", status_code=204)
def delete_recording(db: DB, user_id: User, recording_id: UUID) -> None:
    if not recordings.delete_recording(db, user_id, recording_id):
        raise HTTPException(404, "recording not found")


@app.get("/v1/recordings/{recording_id}/predictions")
def get_predictions(db: DB, user_id: User, recording_id: UUID) -> dict:
    recording = _own_recording(db, user_id, recording_id)
    if recording["status"] != "completed":
        raise HTTPException(409, f"recording is {recording['status']}")
    version = recording["model_version"]
    return {
        "model_version": version,
        "windows": recordings.get_predictions(db, recording_id, version),
    }


class WebhookIn(BaseModel):
    url: HttpUrl
    events: list[Literal[webhooks.EVENTS]] = Field(
        default=list(webhooks.EVENTS), min_length=1
    )


@app.post("/v1/webhooks", status_code=201)
def create_webhook(db: DB, user_id: User, body: WebhookIn) -> dict:
    try:
        return webhooks.create_webhook(
            db, user_id, str(body.url), sorted(set(body.events))
        )
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.get("/v1/webhooks")
def list_webhooks(db: DB, user_id: User) -> list[dict]:
    return webhooks.list_webhooks(db, user_id)


@app.delete("/v1/webhooks/{webhook_id}", status_code=204)
def delete_webhook(db: DB, user_id: User, webhook_id: UUID) -> None:
    if not webhooks.delete_webhook(db, user_id, webhook_id):
        raise HTTPException(404, "webhook not found")
