from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Header
from pydantic import BaseModel, Field, HttpUrl

from app.api.common import DB, Paging, User
from app.openapi import SIGNATURE, RecordingEvent, doc
from app.schemas import NewWebhook, Page, WebhookOut
from app.services.webhooks import EVENTS, Webhooks

router = APIRouter()
events = APIRouter()


class WebhookIn(BaseModel):
    url: HttpUrl
    events: list[Literal[EVENTS]] = Field(default=list(EVENTS), min_length=1)


@router.post("/v1/webhooks", status_code=201, **doc("create_webhook"))
def create_webhook(db: DB, user: User, body: WebhookIn) -> NewWebhook:
    return Webhooks(db).create(user.user_id, str(body.url), sorted(set(body.events)))


@router.get("/v1/webhooks", **doc("list_webhooks"))
def list_webhooks(db: DB, user: User, paging: Paging) -> Page[WebhookOut]:
    return Webhooks(db).for_user(user.user_id, paging)


@router.delete("/v1/webhooks/{webhook_id}", status_code=204, **doc("delete_webhook"))
def delete_webhook(db: DB, user: User, webhook_id: UUID) -> None:
    Webhooks(db).delete(user.user_id, webhook_id)


@events.post("recording.completed", summary="A recording was scored", description=SIGNATURE)
def recording_completed(body: RecordingEvent, x_eeg_signature: Annotated[str, Header()]) -> None:
    return None


@events.post("recording.failed", summary="A recording could not be scored", description=SIGNATURE)
def recording_failed(body: RecordingEvent, x_eeg_signature: Annotated[str, Header()]) -> None:
    return None
