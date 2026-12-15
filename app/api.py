import logging
import os
from dataclasses import dataclass
from typing import Annotated, Literal
from uuid import UUID

from fastapi import (
    Cookie,
    Depends,
    FastAPI,
    Form,
    Header,
    Path,
    Query,
    Request,
    Response,
    Security,
    UploadFile,
)
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field, HttpUrl
from sqlalchemy.orm import Session

from app import config, tasks
from app.db import session, setup_logging
from app.ingest import parse_upload
from app.openapi import (
    DESCRIPTION,
    SESSION_COOKIE,
    SIGNATURE,
    TAGS,
    RecordingEvent,
    api_key_header,
    doc,
    session_cookie,
)
from app.schemas import (
    ApiKeyOut,
    ModelVersionOut,
    NewApiKey,
    NewWebhook,
    Page,
    PredictionPage,
    ProfileOut,
    RecordingOut,
    TrainingJobOut,
    WebhookOut,
)
from app.services.accounts import Accounts
from app.services.base import Pagination
from app.services.errors import Forbidden, TooLarge, TooMany, Unauthorized, UserError
from app.services.keys import ApiKeys
from app.services.limits import limiter
from app.services.recordings import Recordings
from app.services.storage import signals
from app.services.training import MODEL_TYPES, ModelCatalog, TrainingJobs
from app.services.webhooks import EVENTS, Webhooks

setup_logging()
log = logging.getLogger(__name__)
app = FastAPI(
    title="EEG harmful brain activity",
    description=DESCRIPTION,
    openapi_tags=TAGS,
    docs_url=None,
    redoc_url=None,
)
Instrumentator(should_group_status_codes=False).instrument(app).expose(app, include_in_schema=False)

COOKIE_FLAGS = {"httponly": True, "secure": True, "samesite": "strict"}
SAFE_METHODS = ("GET", "HEAD", "OPTIONS")
BASE_CSP = "default-src 'self'; style-src 'self' 'unsafe-inline'"
CSP = f"{BASE_CSP}; frame-ancestors 'none'"
DOCS_CSP = f"{BASE_CSP}; frame-ancestors 'self'; img-src 'self' data:; font-src 'self' data:"
DOCS_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="/favicon.svg?v=2" type="image/svg+xml">
<title>EEG harmful brain activity API</title>
</head>
<body>
<div id="docs"></div>
<script src="/scalar/standalone.js"></script>
<script src="/scalar/init.js?v=12"></script>
</body>
</html>
"""


@app.middleware("http")
async def browser_writes_need_the_viewer_origin(request: Request, call_next):
    from_browser = SESSION_COOKIE in request.cookies or request.url.path == "/v1/session"
    if request.method not in SAFE_METHODS and from_browser and request.headers.get("origin") != config.PUBLIC_ORIGIN:
        return JSONResponse({"detail": "requests must come from the viewer"}, 403)
    return await call_next(request)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["Content-Security-Policy"] = DOCS_CSP if request.url.path == "/docs" else CSP
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    if not request.url.path.startswith("/assets/"):
        response.headers.setdefault("Cache-Control", "no-cache")
    return response


@app.exception_handler(UserError)
def user_error(request: Request, error: UserError) -> JSONResponse:
    return JSONResponse({"detail": str(error)}, error.status_code, headers=error.headers)


def _db():
    with session() as db:
        yield db


DB = Annotated[Session, Depends(_db, scope="function")]
SessionCookie = Annotated[str, Cookie(alias=SESSION_COOKIE, include_in_schema=False)]


@dataclass(frozen=True)
class Principal:
    user_id: int
    session: str | None = None

    @classmethod
    def authenticate(
        cls,
        db: DB,
        x_api_key: Annotated[str | None, Security(api_key_header)] = None,
        session: Annotated[str | None, Security(session_cookie)] = None,
    ) -> "Principal":
        x_api_key, session = x_api_key or "", session or ""
        if x_api_key:
            user_id = ApiKeys(db).user_for(x_api_key)
        else:
            user_id = Accounts(db).user_for(session) if session else None
        if user_id is None:
            raise Unauthorized("missing, invalid or expired X-API-Key or login")
        if parts := ApiKeys.split(x_api_key):
            limiter.check("key", parts[0], config.REQUESTS_PER_MINUTE_PER_KEY, 60)
        limiter.check("user", user_id, config.REQUESTS_PER_MINUTE_PER_USER, 60)
        return cls(user_id, None if x_api_key else session)


@dataclass(frozen=True)
class ViewerSession(Principal):
    session: str = ""

    @classmethod
    def require(cls, principal: Annotated[Principal, Depends(Principal.authenticate)]) -> "ViewerSession":
        if principal.session is None:
            raise Forbidden("log in to the viewer to manage your account")
        return cls(principal.user_id, principal.session)


User = Annotated[Principal, Depends(Principal.authenticate)]
Viewer = Annotated[ViewerSession, Depends(ViewerSession.require)]


@dataclass(frozen=True)
class AdminSession(ViewerSession):
    @classmethod
    def require_admin(cls, db: DB, viewer: Viewer) -> "AdminSession":
        if not Accounts(db).is_admin(viewer.user_id):
            raise Forbidden("only admins can train and promote models")
        return cls(viewer.user_id, viewer.session)


Admin = Annotated[AdminSession, Depends(AdminSession.require_admin)]


@app.get("/healthz", include_in_schema=False)
def healthz() -> dict:
    return {"ok": True}


@app.get("/docs", include_in_schema=False, response_class=HTMLResponse)
def api_reference() -> str:
    return DOCS_PAGE


class LoginIn(BaseModel):
    email: str = Field(max_length=320)
    password: str = Field(max_length=1024)


@app.post("/v1/session", status_code=204, **doc("login"))
def login(db: DB, request: Request, body: LoginIn, response: Response) -> None:
    client = request.client.host if request.client else "unknown"
    limiter.check("login-client", client, config.LOGINS_PER_15_MINUTES * 5, 900)
    limiter.check(
        "login",
        f"{Accounts.normalize(body.email)}:{client}",
        config.LOGINS_PER_15_MINUTES,
        900,
    )
    token = Accounts(db).login(body.email, body.password)
    if token is None:
        raise Unauthorized("wrong email or password")
    response.set_cookie(SESSION_COOKIE, token, max_age=config.SESSION_DAYS * 86400, **COOKIE_FLAGS)


@app.delete("/v1/session", status_code=204, **doc("logout"))
def logout(db: DB, response: Response, session: SessionCookie = "") -> None:
    if session:
        Accounts(db).logout(session)
    response.delete_cookie(SESSION_COOKIE, **COOKIE_FLAGS)


@app.get("/v1/me", **doc("get_me"))
def get_me(db: DB, user: User) -> ProfileOut:
    return Accounts(db).profile(user.user_id)


class PasswordIn(BaseModel):
    current_password: str = Field(max_length=1024)
    new_password: str = Field(max_length=1024)


class ConfirmIn(BaseModel):
    password: str = Field(max_length=1024)


def _confirm_password(db: Session, user: Principal, password: str) -> None:
    limiter.check("password", user.user_id, config.LOGINS_PER_15_MINUTES, 900)
    Accounts(db).confirm_password(user.user_id, password)


@app.put("/v1/me/password", status_code=204, **doc("change_password"))
def change_password(db: DB, user: Viewer, body: PasswordIn) -> None:
    _confirm_password(db, user, body.current_password)
    Accounts(db).change_password(user.user_id, body.new_password, user.session)


@app.delete("/v1/me/sessions", status_code=204, **doc("logout_others"))
def logout_others(db: DB, user: Viewer) -> None:
    Accounts(db).logout_others(user.user_id, user.session)


@app.post("/v1/me/delete", status_code=204, **doc("delete_account"))
def delete_account(db: DB, user: Viewer, body: ConfirmIn, response: Response) -> None:
    _confirm_password(db, user, body.password)
    Accounts(db).delete(user.user_id)
    response.delete_cookie(SESSION_COOKIE, **COOKIE_FLAGS)


def pagination(
    page: Annotated[int, Query(ge=1, le=config.MAX_PAGE, description="Page number, starting at 1.")] = 1,
    page_size: Annotated[int, Query(ge=1, le=config.MAX_PAGE_SIZE, description="Items per page.")] = config.PAGE_SIZE,
) -> Pagination:
    return Pagination(page, page_size)


Paging = Annotated[Pagination, Depends(pagination)]


class KeyIn(BaseModel):
    name: str = Field(default="", max_length=100)
    days: int = Field(default=config.API_KEY_DAYS, ge=1, le=365)


@app.get("/v1/keys", **doc("list_keys"))
def list_keys(db: DB, user: Viewer, paging: Paging) -> Page[ApiKeyOut]:
    return ApiKeys(db).for_user(user.user_id, paging)


@app.post("/v1/keys", status_code=201, **doc("create_key"))
def create_key(db: DB, user: Viewer, body: KeyIn) -> NewApiKey:
    api_key, full_key = ApiKeys(db).create(user.user_id, body.name.strip(), body.days)
    stored_fields = ApiKeyOut.model_validate(api_key).model_dump()
    return NewApiKey(key=full_key, **stored_fields)


@app.delete("/v1/keys/{prefix}", status_code=204, **doc("revoke_key"))
def revoke_key(db: DB, user: Viewer, prefix: str) -> None:
    ApiKeys(db).revoke(prefix, user.user_id)


@app.get("/v1/recordings", **doc("list_recordings"))
def list_recordings(db: DB, user: User, paging: Paging) -> Page[RecordingOut]:
    return Recordings(db).for_user(user.user_id, paging)


LABEL_LENGTH = 100


def clean_label(label: str | None) -> str | None:
    return (label or "").strip() or None


class LabelIn(BaseModel):
    label: str | None = Field(default=None, max_length=LABEL_LENGTH)


class UploadAccepted(BaseModel):
    id: UUID
    status: Literal["queued"]


@app.post("/v1/recordings", status_code=202, **doc("upload_recording"))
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
    try:
        tasks.process_recording.delay(str(recording_id))
    except Exception:
        log.exception(
            "could not enqueue the recording, so requeue_stuck will resend it",
            extra={"recording_id": recording_id},
        )
    return UploadAccepted(id=recording_id, status="queued")


@app.patch("/v1/recordings/{recording_id}", **doc("rename_recording"))
def rename_recording(db: DB, user: User, recording_id: UUID, body: LabelIn) -> RecordingOut:
    return Recordings(db).rename(user.user_id, recording_id, clean_label(body.label))


@app.get("/v1/recordings/{recording_id}", **doc("get_recording"))
def get_recording(db: DB, user: User, recording_id: UUID) -> RecordingOut:
    return Recordings(db).get(user.user_id, recording_id)


@app.delete("/v1/recordings/{recording_id}", status_code=204, **doc("delete_recording"))
def delete_recording(db: DB, user: User, recording_id: UUID) -> None:
    Recordings(db).delete(user.user_id, recording_id)


@app.get("/v1/recordings/{recording_id}/predictions", **doc("get_predictions"))
def get_predictions(db: DB, user: User, recording_id: UUID, paging: Paging) -> PredictionPage:
    return Recordings(db).predictions(user.user_id, recording_id, paging)


@app.get("/v1/recordings/{recording_id}/signal", **doc("get_signal"))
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


class WebhookIn(BaseModel):
    url: HttpUrl
    events: list[Literal[EVENTS]] = Field(default=list(EVENTS), min_length=1)


@app.post("/v1/webhooks", status_code=201, **doc("create_webhook"))
def create_webhook(db: DB, user: User, body: WebhookIn) -> NewWebhook:
    return Webhooks(db).create(user.user_id, str(body.url), sorted(set(body.events)))


@app.get("/v1/webhooks", **doc("list_webhooks"))
def list_webhooks(db: DB, user: User, paging: Paging) -> Page[WebhookOut]:
    return Webhooks(db).for_user(user.user_id, paging)


@app.delete("/v1/webhooks/{webhook_id}", status_code=204, **doc("delete_webhook"))
def delete_webhook(db: DB, user: User, webhook_id: UUID) -> None:
    Webhooks(db).delete(user.user_id, webhook_id)


class TrainingIn(BaseModel):
    model_type: Literal[MODEL_TYPES]


@app.post("/v1/admin/training", status_code=202, **doc("start_training"))
def start_training(db: DB, admin: Admin, body: TrainingIn) -> TrainingJobOut:
    job = TrainingJobs(db).create(admin.user_id, body.model_type)
    db.commit()
    try:
        tasks.train_model.delay(str(job.id))
    except Exception:
        log.exception(
            "could not enqueue the training job, so requeue_stuck will resend it",
            extra={"training_job_id": job.id},
        )
    return job


@app.get("/v1/admin/training", **doc("list_training_jobs"))
def list_training_jobs(db: DB, admin: Admin, paging: Paging) -> Page[TrainingJobOut]:
    return TrainingJobs(db).recent(paging)


@app.get("/v1/admin/models", **doc("list_models"))
def list_models(admin: Admin, paging: Paging) -> Page[ModelVersionOut]:
    return ModelCatalog().versions(paging)


@app.post("/v1/admin/models/{version}/promote", **doc("promote_model"))
def promote_model(admin: Admin, version: Annotated[str, Path(pattern=r"^[0-9]+$")]) -> ModelVersionOut:
    return ModelCatalog().promote(version)


@app.webhooks.post("recording.completed", summary="A recording was scored", description=SIGNATURE)
def recording_completed(body: RecordingEvent, x_eeg_signature: Annotated[str, Header()]) -> None:
    return None


@app.webhooks.post("recording.failed", summary="A recording could not be scored", description=SIGNATURE)
def recording_failed(body: RecordingEvent, x_eeg_signature: Annotated[str, Header()]) -> None:
    return None


app.mount(
    "/",
    StaticFiles(directory=os.environ.get("WEB_DIR", "web/dist"), html=True, check_dir=False),
    name="web",
)
