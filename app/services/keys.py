import hashlib
import hmac
import secrets

from app import config
from app.services.base import Repository
from app.services.errors import NotFound, Rejected


class ApiKeys(Repository):
    SCHEME = "eeg"

    @staticmethod
    def digest(secret: str) -> bytes:
        if not config.API_KEY_PEPPER:
            raise RuntimeError("API_KEY_PEPPER is not set")
        return hmac.new(
            config.API_KEY_PEPPER.encode(), secret.encode(), hashlib.sha256
        ).digest()

    @classmethod
    def split(cls, key: str) -> tuple[str, str] | None:
        parts = key.split("_", 2)
        return (
            (parts[1], parts[2]) if len(parts) == 3 and parts[0] == cls.SCHEME else None
        )

    def create(self, user_id: int, name: str, days: int) -> dict:
        prefix, secret = secrets.token_hex(4), secrets.token_urlsafe(32)
        with self.db.transaction():
            active = self.count(
                "SELECT 1 FROM api_keys WHERE user_id = %s AND revoked_at IS NULL AND expires_at > now()",
                user_id,
            )
            if active >= config.MAX_API_KEYS:
                raise Rejected(
                    f"at most {config.MAX_API_KEYS} active keys per user; revoke one first"
                )
            row = self.one(
                """INSERT INTO api_keys (prefix, user_id, secret_hmac, name, expires_at)
                   VALUES (%s, %s, %s, %s, now() + make_interval(days => %s))
                   RETURNING prefix, name, created_at, expires_at""",
                prefix, user_id, self.digest(secret), name, days,
            )  # fmt: skip
        return {"key": f"{self.SCHEME}_{prefix}_{secret}", **row}

    def for_user(self, user_id: int) -> list[dict]:
        return self.all(
            """SELECT prefix, name, created_at, last_used_at, expires_at, revoked_at
               FROM api_keys WHERE user_id = %s ORDER BY created_at DESC""",
            user_id,
        )

    def revoke(self, prefix: str, user_id: int | None = None) -> None:
        sql = "UPDATE api_keys SET revoked_at = now() WHERE prefix = %s AND revoked_at IS NULL"
        revoked = (
            self.changed(sql, prefix)
            if user_id is None
            else self.changed(f"{sql} AND user_id = %s", prefix, user_id)
        )
        if not revoked:
            raise NotFound("no active key with that prefix")

    def user_for(self, key: str) -> int | None:
        if not (parts := self.split(key)):
            return None
        prefix, secret = parts
        row = self.one(
            """SELECT user_id, secret_hmac, last_used_at < now() - interval '1 minute' IS NOT FALSE AS stale
               FROM api_keys WHERE prefix = %s AND revoked_at IS NULL AND expires_at > now()""",
            prefix,
        )
        if not row or not hmac.compare_digest(row["secret_hmac"], self.digest(secret)):
            return None
        if row["stale"]:
            self.execute(
                "UPDATE api_keys SET last_used_at = now() WHERE prefix = %s", prefix
            )
        return row["user_id"]
