import hashlib
import hmac
import secrets
from datetime import UTC, datetime, timedelta

from sqlalchemy import func, select

from app import config
from app.models import ApiKey
from app.services.base import FIRST_PAGE, Pagination, Repository
from app.services.errors import NotFound, Rejected

ACTIVE = (ApiKey.revoked_at.is_(None), ApiKey.expires_at > func.now())


class ApiKeys(Repository):
    SCHEME = "eeg"

    @staticmethod
    def digest(secret: str) -> bytes:
        if not config.API_KEY_PEPPER:
            raise RuntimeError("API_KEY_PEPPER is not set")
        return hmac.new(config.API_KEY_PEPPER.encode(), secret.encode(), hashlib.sha256).digest()

    @classmethod
    def split(cls, key: str) -> tuple[str, str] | None:
        parts = key.split("_", 2)
        return (parts[1], parts[2]) if len(parts) == 3 and parts[0] == cls.SCHEME else None

    def create(self, user_id: int, name: str, days: int) -> tuple[ApiKey, str]:
        active = self.db.scalar(select(func.count()).where(ApiKey.user_id == user_id, *ACTIVE))
        if active >= config.MAX_API_KEYS:
            raise Rejected(f"at most {config.MAX_API_KEYS} active keys per user; revoke one first")
        prefix, secret = secrets.token_hex(4), secrets.token_urlsafe(32)
        api_key = ApiKey(
            prefix=prefix,
            user_id=user_id,
            secret_hmac=self.digest(secret),
            name=name,
            expires_at=datetime.now(UTC) + timedelta(days=days),
        )
        self.db.add(api_key)
        self.db.flush()
        return api_key, f"{self.SCHEME}_{prefix}_{secret}"

    def for_user(self, user_id: int, pagination: Pagination = FIRST_PAGE) -> dict:
        return self.page(select(ApiKey).where(ApiKey.user_id == user_id).order_by(ApiKey.created_at.desc()), pagination)

    def revoke(self, prefix: str, user_id: int | None = None) -> None:
        query = select(ApiKey).where(ApiKey.prefix == prefix, ApiKey.revoked_at.is_(None))
        if user_id is not None:
            query = query.where(ApiKey.user_id == user_id)
        api_key = self.db.scalar(query)
        if api_key is None:
            raise NotFound("no active key with that prefix")
        api_key.revoked_at = datetime.now(UTC)

    def user_for(self, key: str) -> int | None:
        if not (parts := self.split(key)):
            return None
        prefix, secret = parts
        api_key = self.db.scalar(select(ApiKey).where(ApiKey.prefix == prefix, *ACTIVE))
        if api_key is None or not hmac.compare_digest(api_key.secret_hmac, self.digest(secret)):
            return None
        if api_key.last_used_at is None or api_key.last_used_at < datetime.now(UTC) - timedelta(minutes=1):
            api_key.last_used_at = datetime.now(UTC)
        return api_key.user_id
