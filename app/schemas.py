from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict


class Out(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class RecordingOut(Out):
    id: UUID
    status: str
    error: str | None
    duration_s: float | None
    model_version: str | None
    top_class: str | None
    top_confidence: float | None
    created_at: datetime
    updated_at: datetime


class ApiKeyOut(Out):
    prefix: str
    name: str
    created_at: datetime
    last_used_at: datetime | None
    expires_at: datetime
    revoked_at: datetime | None


class NewApiKey(ApiKeyOut):
    key: str


class WebhookOut(Out):
    id: UUID
    url: str
    events: list[str]
    created_at: datetime


class NewWebhook(WebhookOut):
    secret: str


class ProfileOut(Out):
    email: str
    created_at: datetime
    sessions: int
