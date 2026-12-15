from datetime import datetime
from typing import Generic, TypeVar
from uuid import UUID

from pydantic import BaseModel, ConfigDict


class Out(BaseModel):
    model_config = ConfigDict(from_attributes=True)


Item = TypeVar("Item")


class Page(BaseModel, Generic[Item]):
    items: list[Item]
    page: int
    page_size: int
    total: int


class PredictionPage(Page[dict[str, float]]):
    model_version: str


class RecordingOut(Out):
    id: UUID
    label: str | None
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


class DeliveryOut(Out):
    status: str
    attempts: int
    last_error: str | None
    next_attempt_at: datetime


class WebhookOut(Out):
    id: UUID
    url: str
    events: list[str]
    created_at: datetime
    last_delivery: DeliveryOut | None = None


class NewWebhook(WebhookOut):
    secret: str


class ProfileOut(Out):
    email: str
    created_at: datetime
    sessions: int
    is_admin: bool


class TrainingJobOut(Out):
    id: UUID
    model_type: str
    status: str
    mlflow_run_id: str | None
    model_version: str | None
    error: str | None
    created_at: datetime
    updated_at: datetime


class ModelVersionOut(Out):
    version: str
    run_id: str
    model_type: str
    feature_version: str | None
    val_kl: float | None
    val_kl_10plus_votes: float | None
    created_at: datetime
    is_production: bool
