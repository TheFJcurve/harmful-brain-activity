"""Webhook registration and signed delivery through the outbox table."""

import hashlib
import hmac
import ipaddress
import json
import logging
import secrets
import socket
import time
from urllib.parse import urlsplit
from uuid import UUID

import httpx
import psycopg

from app import config

log = logging.getLogger(__name__)


EVENTS = ("recording.completed", "recording.failed")
RETRY_DELAYS = (
    60,
    300,
    1800,
    7200,
    43200,
)


def check_webhook_url(url: str) -> str | None:
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("webhook URL must be http:// or https:// with a host")
    if config.WEBHOOK_ALLOW_PRIVATE:
        return None
    try:
        addresses = {
            info[4][0] for info in socket.getaddrinfo(parts.hostname, parts.port or 443)
        }
    except socket.gaierror as e:
        raise ValueError(f"cannot resolve {parts.hostname}") from e
    if any(not ipaddress.ip_address(a.split("%")[0]).is_global for a in addresses):
        raise ValueError("webhook URL must point to a public address")
    return min(addresses)


def create_webhook(
    db: psycopg.Connection,
    user_id: int,
    url: str,
    events: list[str],
) -> dict:
    check_webhook_url(url)
    with db.transaction():
        if (
            db.execute(
                "SELECT count(*) AS n FROM webhooks WHERE user_id = %s", (user_id,)
            ).fetchone()["n"]
            >= config.MAX_WEBHOOKS
        ):
            raise ValueError(
                f"at most {config.MAX_WEBHOOKS} webhooks per user; delete one first"
            )
        return db.execute(
            "INSERT INTO webhooks (user_id, url, secret, events) VALUES (%s, %s, %s, %s) RETURNING id, url, events, secret",
            (user_id, url, f"whsec_{secrets.token_urlsafe(32)}", events),
        ).fetchone()


def list_webhooks(db: psycopg.Connection, user_id: int) -> list[dict]:
    return db.execute(
        "SELECT id, url, events, created_at FROM webhooks WHERE user_id = %s ORDER BY created_at",
        (user_id,),
    ).fetchall()


def delete_webhook(db: psycopg.Connection, user_id: int, webhook_id: UUID) -> bool:
    with db.transaction():
        return (
            db.execute(
                "DELETE FROM webhooks WHERE id = %s AND user_id = %s",
                (webhook_id, user_id),
            ).rowcount
            == 1
        )


def sign(
    secret: str,
    timestamp: int,
    body: bytes,
) -> str:
    digest = hmac.new(
        secret.encode(), f"{timestamp}.".encode() + body, hashlib.sha256
    ).hexdigest()
    return f"t={timestamp},v1={digest}"


def _send(
    url: str,
    secret: str,
    payload: dict,
) -> str | None:
    try:
        ip = check_webhook_url(url)
        body = json.dumps(payload).encode()
        headers = {
            "Content-Type": "application/json",
            "X-EEG-Signature": sign(secret, int(time.time()), body),
        }
        extensions = {}
        if ip:
            parts = urlsplit(url)
            port = f":{parts.port}" if parts.port else ""
            headers["Host"] = parts.hostname + port
            extensions["sni_hostname"] = parts.hostname
            url = parts._replace(
                netloc=(f"[{ip}]" if ":" in ip else ip) + port
            ).geturl()
        with httpx.Client(timeout=10) as client:
            response = client.post(
                url, content=body, headers=headers, extensions=extensions
            )
    except Exception as e:
        return str(e) or type(e).__name__
    return None if response.is_success else f"HTTP {response.status_code}"


def deliver_due(db: psycopg.Connection) -> None:
    while True:
        with db.transaction():
            row = db.execute(
                """SELECT d.id, d.payload, d.attempts, w.url, w.secret
                   FROM webhook_deliveries d JOIN webhooks w ON w.id = d.webhook_id
                   WHERE d.status = 'pending' AND d.next_attempt_at <= now()
                   ORDER BY d.id LIMIT 1 FOR UPDATE OF d SKIP LOCKED"""
            ).fetchone()
            if row is None:
                return
            error = _send(row["url"], row["secret"], row["payload"])
            attempts = row["attempts"] + 1
            status = (
                "delivered"
                if error is None
                else "failed"
                if attempts > len(RETRY_DELAYS)
                else "pending"
            )
            delay = RETRY_DELAYS[attempts - 1] if status == "pending" else 0
            db.execute(
                """UPDATE webhook_deliveries SET status = %s, attempts = %s, last_error = %s,
                   next_attempt_at = now() + make_interval(secs => %s) WHERE id = %s""",
                (status, attempts, error, delay, row["id"]),
            )
            log.info("webhook %s", status, extra={"delivery_id": row["id"]})
