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

from app import config
from app.services.base import Repository
from app.services.errors import NotFound, Rejected

log = logging.getLogger(__name__)

EVENTS = ("recording.completed", "recording.failed")


class WebhookSender:
    TIMEOUT_S = 10

    @staticmethod
    def check_url(url: str) -> str | None:
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise Rejected("webhook URL must be http:// or https:// with a host")
        if config.WEBHOOK_ALLOW_PRIVATE:
            return None
        try:
            addresses = {
                info[4][0]
                for info in socket.getaddrinfo(parts.hostname, parts.port or 443)
            }
        except socket.gaierror as e:
            raise Rejected(f"cannot resolve {parts.hostname}") from e
        if any(not ipaddress.ip_address(a.split("%")[0]).is_global for a in addresses):
            raise Rejected("webhook URL must point to a public address")
        return min(addresses)

    @staticmethod
    def sign(secret: str, timestamp: int, body: bytes) -> str:
        digest = hmac.new(
            secret.encode(), f"{timestamp}.".encode() + body, hashlib.sha256
        ).hexdigest()
        return f"t={timestamp},v1={digest}"

    @staticmethod
    def pinned(url: str, ip: str) -> tuple[str, dict, dict]:
        parts = urlsplit(url)
        port = f":{parts.port}" if parts.port else ""
        host = f"[{ip}]" if ":" in ip else ip
        return (
            parts._replace(netloc=host + port).geturl(),
            {"Host": parts.hostname + port},
            {"sni_hostname": parts.hostname},
        )

    def send(
        self, client: httpx.Client, url: str, secret: str, payload: dict
    ) -> str | None:
        try:
            ip = self.check_url(url)
            body = json.dumps(payload).encode()
            headers = {
                "Content-Type": "application/json",
                "X-EEG-Signature": self.sign(secret, int(time.time()), body),
            }
            host, extensions = {}, {}
            if ip:
                url, host, extensions = self.pinned(url, ip)
            response = client.post(
                url, content=body, headers=headers | host, extensions=extensions
            )
        except Exception as e:
            return str(e) or type(e).__name__
        return None if response.is_success else f"HTTP {response.status_code}"


class Webhooks(Repository):
    def create(self, user_id: int, url: str, events: list[str]) -> dict:
        WebhookSender.check_url(url)
        with self.db.transaction():
            if (
                self.count("SELECT 1 FROM webhooks WHERE user_id = %s", user_id)
                >= config.MAX_WEBHOOKS
            ):
                raise Rejected(
                    f"at most {config.MAX_WEBHOOKS} webhooks per user; delete one first"
                )
            return self.one(
                "INSERT INTO webhooks (user_id, url, secret, events) VALUES (%s, %s, %s, %s) RETURNING id, url, events, secret",
                user_id, url, f"whsec_{secrets.token_urlsafe(32)}", events,
            )  # fmt: skip

    def for_user(self, user_id: int) -> list[dict]:
        return self.all(
            "SELECT id, url, events, created_at FROM webhooks WHERE user_id = %s ORDER BY created_at",
            user_id,
        )

    def delete(self, user_id: int, webhook_id: UUID) -> None:
        if not self.changed(
            "DELETE FROM webhooks WHERE id = %s AND user_id = %s", webhook_id, user_id
        ):
            raise NotFound("webhook not found")


class WebhookOutbox(Repository):
    RETRY_DELAYS_S = (60, 300, 1800, 7200, 43200)
    sender = WebhookSender()

    def enqueue(self, user_id: int, event: str, payload: dict) -> int:
        return self.execute(
            """INSERT INTO webhook_deliveries (webhook_id, payload)
               SELECT id, %s FROM webhooks WHERE user_id = %s AND %s = ANY (events)""",
            json.dumps({"event": event, **payload}), user_id, event,
        ).rowcount  # fmt: skip

    def deliver_due(self) -> None:
        with httpx.Client(timeout=self.sender.TIMEOUT_S) as client:
            while self.deliver_next(client):
                pass

    def deliver_next(self, client: httpx.Client) -> bool:
        with self.db.transaction():
            row = self.one(
                """SELECT d.id, d.payload, d.attempts, w.url, w.secret
                   FROM webhook_deliveries d JOIN webhooks w ON w.id = d.webhook_id
                   WHERE d.status = 'pending' AND d.next_attempt_at <= now()
                   ORDER BY d.id LIMIT 1 FOR UPDATE OF d SKIP LOCKED"""
            )
            if row is None:
                return False
            error = self.sender.send(client, row["url"], row["secret"], row["payload"])
            attempts = row["attempts"] + 1
            status, delay = self.outcome(error, attempts)
            self.execute(
                """UPDATE webhook_deliveries SET status = %s, attempts = %s, last_error = %s,
                   next_attempt_at = now() + make_interval(secs => %s) WHERE id = %s""",
                status, attempts, error, delay, row["id"],
            )  # fmt: skip
            log.info("webhook %s", status, extra={"delivery_id": row["id"]})
        return True

    def outcome(self, error: str | None, attempts: int) -> tuple[str, int]:
        if error is None:
            return "delivered", 0
        if attempts > len(self.RETRY_DELAYS_S):
            return "failed", 0
        return "pending", self.RETRY_DELAYS_S[attempts - 1]
