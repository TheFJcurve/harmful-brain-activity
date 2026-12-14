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
    with db.transaction():
        user_id = db.execute(
            "INSERT INTO users (email) VALUES (%s) ON CONFLICT (email) DO UPDATE SET email = EXCLUDED.email RETURNING id",
            (email,),
        ).fetchone()["id"]
        created = create_key_for_user(db, user_id, "cli", days)
    return created["key"], created["expires_at"]


def create_key_for_user(
    db: psycopg.Connection, user_id: int, name: str, days: int
) -> dict:
    prefix, secret = secrets.token_hex(4), secrets.token_urlsafe(32)
    with db.transaction():
        active = db.execute(
            "SELECT count(*) AS n FROM api_keys WHERE user_id = %s AND revoked_at IS NULL AND expires_at > now()",
            (user_id,),
        ).fetchone()["n"]
        if active >= config.MAX_API_KEYS:
            raise ValueError(
                f"at most {config.MAX_API_KEYS} active keys per user; revoke one first"
            )
        row = db.execute(
            """INSERT INTO api_keys (prefix, user_id, secret_hmac, name, expires_at)
               VALUES (%s, %s, %s, %s, now() + make_interval(days => %s))
               RETURNING prefix, name, created_at, expires_at""",
            (prefix, user_id, _key_digest(secret), name, days),
        ).fetchone()
    return {"key": f"eeg_{prefix}_{secret}", **row}


def list_keys(db: psycopg.Connection, user_id: int) -> list[dict]:
    return db.execute(
        """SELECT prefix, name, created_at, last_used_at, expires_at, revoked_at
           FROM api_keys WHERE user_id = %s ORDER BY created_at DESC""",
        (user_id,),
    ).fetchall()


def revoke_api_key(
    db: psycopg.Connection, prefix: str, user_id: int | None = None
) -> bool:
    with db.transaction():
        return (
            db.execute(
                """UPDATE api_keys SET revoked_at = now()
                   WHERE prefix = %s AND revoked_at IS NULL AND (%s::bigint IS NULL OR user_id = %s)""",
                (prefix, user_id, user_id),
            ).rowcount
            == 1
        )


def user_for_key(db: psycopg.Connection, key: str) -> int | None:
    parts = key.split("_", 2)
    if len(parts) != 3 or parts[0] != "eeg":
        return None
    row = db.execute(
        "SELECT user_id, secret_hmac FROM api_keys WHERE prefix = %s AND revoked_at IS NULL AND expires_at > now()",
        (parts[1],),
    ).fetchone()
    if row and hmac.compare_digest(row["secret_hmac"], _key_digest(parts[2])):
        db.execute(  # at most one write a minute per key
            """UPDATE api_keys SET last_used_at = now() WHERE prefix = %s
               AND (last_used_at IS NULL OR last_used_at < now() - interval '1 minute')""",
            (parts[1],),
        )
        return row["user_id"]
    return None
