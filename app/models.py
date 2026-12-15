from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import BigInteger, DateTime, ForeignKey, Index, LargeBinary, Text, false, func
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, REAL
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    type_annotation_map = {
        str: Text,
        bytes: LargeBinary,
        float: REAL,
        datetime: DateTime(timezone=True),
        dict: JSONB,
    }
    __mapper_args__ = {"eager_defaults": True}


def owner() -> Mapped[int]:
    return mapped_column(BigInteger, ForeignKey("users.id", ondelete="CASCADE"))


def created() -> Mapped[datetime]:
    return mapped_column(server_default=func.now())


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    email: Mapped[str] = mapped_column(unique=True)
    password_hash: Mapped[str | None]
    is_admin: Mapped[bool] = mapped_column(server_default=false())
    created_at: Mapped[datetime] = created()


class ApiKey(Base):
    __tablename__ = "api_keys"
    __table_args__ = (Index("api_keys_user", "user_id"),)
    prefix: Mapped[str] = mapped_column(primary_key=True)
    user_id: Mapped[int] = owner()
    secret_hmac: Mapped[bytes]
    name: Mapped[str] = mapped_column(server_default="")
    created_at: Mapped[datetime] = created()
    last_used_at: Mapped[datetime | None]
    expires_at: Mapped[datetime]
    revoked_at: Mapped[datetime | None]


class LoginSession(Base):
    __tablename__ = "sessions"
    __table_args__ = (Index("sessions_user", "user_id"),)
    token_sha256: Mapped[bytes] = mapped_column(primary_key=True)
    user_id: Mapped[int] = owner()
    expires_at: Mapped[datetime]


class Recording(Base):
    __tablename__ = "recordings"
    __table_args__ = (
        Index("recordings_created", "created_at"),
        Index("recordings_user", "user_id", "created_at"),
    )
    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    user_id: Mapped[int] = owner()
    status: Mapped[str] = mapped_column(server_default="queued")
    error: Mapped[str | None]
    label: Mapped[str | None]
    duration_s: Mapped[float | None]
    model_version: Mapped[str | None]
    top_class: Mapped[str | None]
    top_confidence: Mapped[float | None]
    created_at: Mapped[datetime] = created()
    updated_at: Mapped[datetime] = created()


class Feature(Base):
    __tablename__ = "features"
    recording_id: Mapped[UUID] = mapped_column(ForeignKey("recordings.id", ondelete="CASCADE"), primary_key=True)
    feature_version: Mapped[str] = mapped_column(primary_key=True)
    window_start_s: Mapped[int] = mapped_column(primary_key=True)
    vals: Mapped[list[float]] = mapped_column(ARRAY(REAL))


class Prediction(Base):
    __tablename__ = "predictions"
    recording_id: Mapped[UUID] = mapped_column(ForeignKey("recordings.id", ondelete="CASCADE"), primary_key=True)
    model_version: Mapped[str] = mapped_column(primary_key=True)
    window_start_s: Mapped[int] = mapped_column(primary_key=True)
    probabilities: Mapped[list[float]] = mapped_column(ARRAY(REAL))


class Webhook(Base):
    __tablename__ = "webhooks"
    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    user_id: Mapped[int] = owner()
    url: Mapped[str]
    secret: Mapped[str]
    events: Mapped[list[str]] = mapped_column(ARRAY(Text))
    created_at: Mapped[datetime] = created()


class WebhookDelivery(Base):
    __tablename__ = "webhook_deliveries"
    __table_args__ = (
        Index(
            "webhook_deliveries_due",
            "next_attempt_at",
            postgresql_where="status = 'pending'",
        ),
    )
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    webhook_id: Mapped[UUID] = mapped_column(ForeignKey("webhooks.id", ondelete="CASCADE"))
    payload: Mapped[dict]
    status: Mapped[str] = mapped_column(server_default="pending")
    attempts: Mapped[int] = mapped_column(server_default="0")
    next_attempt_at: Mapped[datetime] = created()
    last_error: Mapped[str | None]
    webhook: Mapped[Webhook] = relationship()


class TrainingJob(Base):
    __tablename__ = "training_jobs"
    __table_args__ = (Index("training_jobs_created", "created_at"),)
    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    requested_by: Mapped[int | None] = mapped_column(BigInteger, ForeignKey("users.id", ondelete="SET NULL"))
    model_type: Mapped[str]
    status: Mapped[str] = mapped_column(server_default="queued")
    mlflow_run_id: Mapped[str | None]
    model_version: Mapped[str | None]
    error: Mapped[str | None]
    created_at: Mapped[datetime] = created()
    updated_at: Mapped[datetime] = created()
