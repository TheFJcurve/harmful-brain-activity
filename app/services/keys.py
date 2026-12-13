"""API keys: eeg_<prefix>_<secret>, stored as an HMAC of the secret."""

import hashlib
import hmac
import secrets

import psycopg

from app import config


def _key_digest(secret: str) -> bytes:
    if not config.API_KEY_PEPPER:
        raise RuntimeError("API_KEY_PEPPER is not set")
    return hmac.new(
        config.API_KEY_PEPPER.encode(), secret.encode(), hashlib.sha256
    ).digest()


def create_api_key(
    db: psycopg.Connection,
    email: str,
    days: int = config.API_KEY_DAYS,
) -> tuple[str, object]:
    prefix, secret = secrets.token_hex(4), secrets.token_urlsafe(32)
    with db.transaction():
        user_id = db.execute(
            "INSERT INTO users (email) VALUES (%s) ON CONFLICT (email) DO UPDATE SET email = EXCLUDED.email RETURNING id",
            (email,),
        ).fetchone()["id"]
        expires_at = db.execute(
            """INSERT INTO api_keys (prefix, user_id, secret_hmac, expires_at)
               VALUES (%s, %s, %s, now() + make_interval(days => %s)) RETURNING expires_at""",
            (prefix, user_id, _key_digest(secret), days),
        ).fetchone()["expires_at"]
    return f"eeg_{prefix}_{secret}", expires_at


def revoke_api_key(db: psycopg.Connection, prefix: str) -> bool:
    with db.transaction():
        return (
            db.execute(
                "UPDATE api_keys SET revoked_at = now() WHERE prefix = %s AND revoked_at IS NULL",
                (prefix,),
            ).rowcount
            == 1
        )


def user_for_key(db: psycopg.Connection, key: str) -> int | None:
    parts = key.split("_", 2)
    if len(parts) != 3 or parts[0] != "eeg":
        return None
    row = db.execute(  # prefix is the primary key, so this is an index lookup
        "SELECT user_id, secret_hmac FROM api_keys WHERE prefix = %s AND revoked_at IS NULL AND expires_at > now()",
        (parts[1],),
    ).fetchone()
    if row and hmac.compare_digest(row["secret_hmac"], _key_digest(parts[2])):
        return row["user_id"]
    return None
