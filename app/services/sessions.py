import hashlib
import secrets

import psycopg
from argon2 import PasswordHasher
from argon2.exceptions import VerificationError

from app import config

_hasher = PasswordHasher()
_DUMMY_HASH = _hasher.hash(secrets.token_urlsafe(16))


def set_password(db: psycopg.Connection, email: str, password: str) -> None:
    if len(password) < config.MIN_PASSWORD_LENGTH:
        raise ValueError(
            f"password must be at least {config.MIN_PASSWORD_LENGTH} characters"
        )
    with db.transaction():
        user_id = db.execute(
            """INSERT INTO users (email, password_hash) VALUES (%s, %s)
               ON CONFLICT (email) DO UPDATE SET password_hash = EXCLUDED.password_hash RETURNING id""",
            (email, _hasher.hash(password)),
        ).fetchone()["id"]
        db.execute("DELETE FROM sessions WHERE user_id = %s", (user_id,))


def login(db: psycopg.Connection, email: str, password: str) -> str | None:
    row = db.execute(
        "SELECT id, password_hash FROM users WHERE email = %s AND password_hash IS NOT NULL",
        (email,),
    ).fetchone()
    try:
        _hasher.verify(row["password_hash"] if row else _DUMMY_HASH, password)
    except VerificationError:
        return None
    if row is None:
        return None
    token = secrets.token_urlsafe(32)
    db.execute(
        "INSERT INTO sessions (token_sha256, user_id, expires_at) VALUES (%s, %s, now() + make_interval(days => %s))",
        (_digest(token), row["id"], config.SESSION_DAYS),
    )
    return token


def profile(db: psycopg.Connection, user_id: int) -> dict:
    return db.execute(
        """SELECT email, created_at,
                  (SELECT count(*) FROM sessions s WHERE s.user_id = u.id AND expires_at > now()) AS sessions
           FROM users u WHERE id = %s""",
        (user_id,),
    ).fetchone()


def check_password(db: psycopg.Connection, user_id: int, password: str) -> bool:
    row = db.execute(
        "SELECT password_hash FROM users WHERE id = %s", (user_id,)
    ).fetchone()
    try:
        return _hasher.verify(row["password_hash"] or _DUMMY_HASH, password)
    except VerificationError:
        return False


def change_password(
    db: psycopg.Connection, user_id: int, new_password: str, keep_token: str
) -> None:
    if len(new_password) < config.MIN_PASSWORD_LENGTH:
        raise ValueError(
            f"password must be at least {config.MIN_PASSWORD_LENGTH} characters"
        )
    with db.transaction():
        db.execute(
            "UPDATE users SET password_hash = %s WHERE id = %s",
            (_hasher.hash(new_password), user_id),
        )
        logout_others(db, user_id, keep_token)


def logout_others(db: psycopg.Connection, user_id: int, keep_token: str) -> None:
    db.execute(
        "DELETE FROM sessions WHERE user_id = %s AND token_sha256 <> %s",
        (user_id, _digest(keep_token)),
    )


def user_for_session(db: psycopg.Connection, token: str) -> int | None:
    row = db.execute(
        "SELECT user_id FROM sessions WHERE token_sha256 = %s AND expires_at > now()",
        (_digest(token),),
    ).fetchone()
    return row["user_id"] if row else None


def logout(db: psycopg.Connection, token: str) -> None:
    db.execute("DELETE FROM sessions WHERE token_sha256 = %s", (_digest(token),))


def purge_expired(db: psycopg.Connection) -> None:
    db.execute("DELETE FROM sessions WHERE expires_at < now()")


def _digest(token: str) -> bytes:
    return hashlib.sha256(token.encode()).digest()
