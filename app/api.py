import logging
from typing import Annotated, Literal
from uuid import UUID

import psycopg
from fastapi import Depends, FastAPI, Header, HTTPException, UploadFile
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field, HttpUrl

from app import config, services, tasks
from app.db import connection, setup_logging

setup_logging()
log = logging.getLogger(__name__)
app = FastAPI(title="EEG harmful brain activity")
Instrumentator().instrument(app).expose(app, include_in_schema=False)


def _db():
    with connection() as db:
        yield db


DB = Annotated[psycopg.Connection, Depends(_db)]


def _user(x_api_key: Annotated[str, Header()] = "") -> int:
    with connection() as db:  # its own short connection, so uploads hold none while streaming to S3
        user_id = services.user_for_key(db, x_api_key)
    if user_id is None:
        raise HTTPException(401, "missing or invalid X-API-Key")
    return user_id


User = Annotated[int, Depends(_user)]


def _own_recording(db: psycopg.Connection, user_id: int, recording_id: UUID) -> dict:
    recording = services.get_recording(db, user_id, recording_id)
    if recording is None:
        raise HTTPException(404, "recording not found")
    return recording


@app.get("/healthz", include_in_schema=False)
def healthz() -> dict:
    return {"ok": True}


@app.post("/v1/recordings", status_code=202)
def upload_recording(user_id: User, file: UploadFile) -> dict:
    if file.size is None or file.size > config.MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"upload limit is {config.MAX_UPLOAD_BYTES // 2**20} MB")
    if file.file.read(4) != b"PAR1":
        raise HTTPException(415, "only parquet files are accepted")
    file.file.seek(0)
    recording_id = services.create_recording(user_id, file.filename or "recording.parquet", file.file)
    try:
        tasks.process_recording.delay(str(recording_id))
    except Exception:
        log.exception("could not enqueue; the requeue job will pick it up", extra={"recording_id": recording_id})
    return {"id": recording_id, "status": "queued"}


@app.get("/v1/recordings/{recording_id}")
def get_recording(db: DB, user_id: User, recording_id: UUID) -> dict:
    return _own_recording(db, user_id, recording_id)


@app.get("/v1/recordings/{recording_id}/predictions")
def get_predictions(db: DB, user_id: User, recording_id: UUID) -> dict:
    recording = _own_recording(db, user_id, recording_id)
    if recording["status"] != "completed":
        raise HTTPException(409, f"recording is {recording['status']}")
    version = recording["model_version"]
    return {"model_version": version, "windows": services.get_predictions(db, recording_id, version)}


class WebhookIn(BaseModel):
    url: HttpUrl
    events: list[Literal[services.EVENTS]] = Field(default=list(services.EVENTS), min_length=1)


@app.post("/v1/webhooks", status_code=201)
def create_webhook(db: DB, user_id: User, body: WebhookIn) -> dict:
    """The response holds the signing secret; it is not shown again."""
    try:
        return services.create_webhook(db, user_id, str(body.url), sorted(set(body.events)))
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.get("/v1/webhooks")
def list_webhooks(db: DB, user_id: User) -> list[dict]:
    return services.list_webhooks(db, user_id)


@app.delete("/v1/webhooks/{webhook_id}", status_code=204)
def delete_webhook(db: DB, user_id: User, webhook_id: UUID) -> None:
    if not services.delete_webhook(db, user_id, webhook_id):
        raise HTTPException(404, "webhook not found")
