import functools
import logging
import os
from typing import Annotated, Literal
from uuid import UUID

import psycopg
from fastapi import (
    Cookie,
    Depends,
    FastAPI,
    Header,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
)
from fastapi.staticfiles import StaticFiles
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field, HttpUrl

from app import config, tasks
from app.db import connection, setup_logging
from app.ingest import InvalidUpload, parse_upload
from app.services import keys, limits, recordings, sessions, webhooks

setup_logging()
log = logging.getLogger(__name__)
app = FastAPI(title="EEG harmful brain activity")

Instrumentator(should_group_status_codes=False).instrument(app).expose(
    app, include_in_schema=False
)


def _db():
    with connection() as db:
        yield db


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'"
    )
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


SESSION_COOKIE = "eeg_session"
DB = Annotated[psycopg.Connection, Depends(_db)]


def _limit(name: str, who: object, limit: int, window_s: int, amount: int = 1) -> None:
    if retry_after := limits.over_limit(name, who, limit, window_s, amount):
        raise HTTPException(
            429,
            f"rate limit reached ({name})",
            headers={"Retry-After": str(retry_after)},
        )


def _auth(
    request: Request,
    x_api_key: Annotated[str, Header()] = "",
    eeg_session: Annotated[str, Cookie()] = "",
) -> tuple[int, str | None]:
    # Cookie writes must come from the viewer itself: sibling *.tail.sargun.ca sites are same-site,
    # so SameSite=Strict alone would let them write with the cookie. Browsers always send Origin on writes.
    cookie_ok = (
        request.method == "GET" or request.headers.get("origin") == config.PUBLIC_ORIGIN
    )
    token = eeg_session if not x_api_key and cookie_ok and eeg_session else None
    with connection() as db:
        if x_api_key:
            user_id = keys.user_for_key(db, x_api_key)
        elif token:
            user_id = sessions.user_for_session(db, token)
        else:
            user_id = None

    if user_id is None:
        raise HTTPException(401, "missing, invalid or expired X-API-Key or login")

    if x_api_key:
        _limit("key", x_api_key.split("_")[1], config.REQUESTS_PER_MINUTE_PER_KEY, 60)
    _limit("user", user_id, config.REQUESTS_PER_MINUTE_PER_USER, 60)
    return user_id, token


def _user(auth: Annotated[tuple[int, str | None], Depends(_auth)]) -> int:
    return auth[0]


def _session(
    auth: Annotated[tuple[int, str | None], Depends(_auth)],
) -> tuple[int, str]:
    if (
        auth[1] is None
    ):  # a leaked API key must not be able to mint keys or change the password
        raise HTTPException(403, "log in to the viewer to manage your account")
    return auth


User = Annotated[int, Depends(_user)]
Session = Annotated[tuple[int, str], Depends(_session)]


def _own_recording(db: psycopg.Connection, user_id: int, recording_id: UUID) -> dict:
    recording = recordings.get_recording(db, user_id, recording_id)
    if recording is None:
        raise HTTPException(404, "recording not found")
    return recording


@app.get("/healthz", include_in_schema=False)
def healthz() -> dict:
    return {"ok": True}


class LoginIn(BaseModel):
    email: str = Field(max_length=320)
    password: str = Field(max_length=1024)


@app.post("/v1/session", status_code=204)
def login(db: DB, body: LoginIn, response: Response) -> None:
    email = body.email.strip().lower()
    _limit("login", email, config.LOGINS_PER_15_MINUTES, 900)
    token = sessions.login(db, email, body.password)
    if token is None:
        raise HTTPException(401, "wrong email or password")
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=config.SESSION_DAYS * 86400,
        httponly=True,
        secure=True,
        samesite="strict",
    )


@app.delete("/v1/session", status_code=204)
def logout(
    db: DB,
    response: Response,
    eeg_session: Annotated[str, Cookie()] = "",
) -> None:
    if eeg_session:
        sessions.logout(db, eeg_session)
    _clear_cookie(response)


def _clear_cookie(response: Response) -> None:
    response.delete_cookie(
        SESSION_COOKIE, httponly=True, secure=True, samesite="strict"
    )


@app.get("/v1/me")
def get_me(db: DB, user_id: User) -> dict:
    return sessions.profile(db, user_id)


class PasswordIn(BaseModel):
    current_password: str = Field(max_length=1024)
    new_password: str = Field(max_length=1024)


def _check_password(db: psycopg.Connection, user_id: int, password: str) -> None:
    _limit("password", user_id, config.LOGINS_PER_15_MINUTES, 900)
    if not sessions.check_password(db, user_id, password):
        raise HTTPException(403, "current password is wrong")


@app.put("/v1/me/password", status_code=204)
def change_password(db: DB, session: Session, body: PasswordIn) -> None:
    user_id, token = session
    _check_password(db, user_id, body.current_password)
    try:
        sessions.change_password(db, user_id, body.new_password, token)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.delete("/v1/me/sessions", status_code=204)
def logout_others(db: DB, session: Session) -> None:
    sessions.logout_others(db, *session)


class ConfirmIn(BaseModel):
    password: str = Field(max_length=1024)


@app.post("/v1/me/delete", status_code=204)
def delete_account(
    db: DB, session: Session, body: ConfirmIn, response: Response
) -> None:
    _check_password(db, session[0], body.password)
    recordings.delete_user(db, session[0])
    _clear_cookie(response)


@app.get("/v1/keys")
def list_keys(db: DB, session: Session) -> list[dict]:
    return keys.list_keys(db, session[0])


class KeyIn(BaseModel):
    name: str = Field(default="", max_length=100)
    days: int = Field(default=config.API_KEY_DAYS, ge=1, le=365)


@app.post("/v1/keys", status_code=201)
def create_key(db: DB, session: Session, body: KeyIn) -> dict:
    try:
        return keys.create_key_for_user(db, session[0], body.name.strip(), body.days)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.delete("/v1/keys/{prefix}", status_code=204)
def revoke_key(db: DB, session: Session, prefix: str) -> None:
    if not keys.revoke_api_key(db, prefix, session[0]):
        raise HTTPException(404, "no active key with that prefix")


@app.get("/v1/recordings")
def list_recordings(db: DB, user_id: User) -> list[dict]:
    return recordings.list_recordings(db, user_id)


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


_signal = functools.lru_cache(maxsize=2)(recordings.load_signal)


@app.get("/v1/recordings/{recording_id}/signal")
def get_signal(
    db: DB,
    user_id: User,
    recording_id: UUID,
    start_s: Annotated[float, Query(ge=0)] = 0,
    end_s: Annotated[float, Query(gt=0)] = 20,
    points: Annotated[int, Query(ge=10, le=config.MAX_SIGNAL_POINTS)] = 2000,
) -> dict:
    _own_recording(db, user_id, recording_id)
    return recordings.signal_view(_signal(recording_id), start_s, end_s, points)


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


app.mount(
    "/",
    StaticFiles(
        directory=os.environ.get("WEB_DIR", "web/dist"), html=True, check_dir=False
    ),
    name="web",
)
