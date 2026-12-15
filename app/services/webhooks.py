import hashlib
import hmac
import ipaddress
import json
import logging
import secrets
import socket
import time
from datetime import timedelta
from urllib.parse import urlsplit
from uuid import UUID

import httpx
from sqlalchemy import func, select

from app import config
from app.models import Webhook, WebhookDelivery
from app.services.base import FIRST_PAGE, Pagination, Repository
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
            addresses = {info[4][0] for info in socket.getaddrinfo(parts.hostname, parts.port or 443)}
        except socket.gaierror as e:
            raise Rejected(f"cannot resolve {parts.hostname}") from e
        if any(not ipaddress.ip_address(a.split("%")[0]).is_global for a in addresses):
            raise Rejected("webhook URL must point to a public address")
        return min(addresses)

    @staticmethod
    def sign(secret: str, timestamp: int, body: bytes) -> str:
        digest = hmac.new(secret.encode(), f"{timestamp}.".encode() + body, hashlib.sha256).hexdigest()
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

    def send(self, client: httpx.Client, url: str, secret: str, payload: dict) -> str | None:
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
            response = client.post(url, content=body, headers=headers | host, extensions=extensions)
        except Exception as e:
            return str(e) or type(e).__name__
        return None if response.is_success else f"HTTP {response.status_code}"


class Webhooks(Repository):
    def create(self, user_id: int, url: str, events: list[str]) -> Webhook:
        WebhookSender.check_url(url)
        registered = self.db.scalar(select(func.count()).where(Webhook.user_id == user_id))
        if registered >= config.MAX_WEBHOOKS:
            raise Rejected(f"at most {config.MAX_WEBHOOKS} webhooks per user; delete one first")
        webhook = Webhook(
            user_id=user_id,
            url=url,
            secret=f"whsec_{secrets.token_urlsafe(32)}",
            events=events,
        )
        self.db.add(webhook)
        self.db.flush()
        return webhook

    def for_user(self, user_id: int, pagination: Pagination = FIRST_PAGE) -> dict:
        page = self.page(select(Webhook).where(Webhook.user_id == user_id).order_by(Webhook.created_at), pagination)
        latest = self.latest_deliveries([webhook.id for webhook in page["items"]])
        for webhook in page["items"]:
            webhook.last_delivery = latest.get(webhook.id)
        return page

    def latest_deliveries(self, webhook_ids: list[UUID]) -> dict[UUID, WebhookDelivery]:
        newest_per_webhook = (
            select(WebhookDelivery)
            .where(WebhookDelivery.webhook_id.in_(webhook_ids))
            .distinct(WebhookDelivery.webhook_id)
            .order_by(WebhookDelivery.webhook_id, WebhookDelivery.id.desc())
        )
        return {delivery.webhook_id: delivery for delivery in self.db.scalars(newest_per_webhook)}

    def delete(self, user_id: int, webhook_id: UUID) -> None:
        webhook = self.db.get(Webhook, webhook_id)
        if webhook is None or webhook.user_id != user_id:
            raise NotFound("webhook not found")
        self.db.delete(webhook)


class WebhookOutbox(Repository):
    RETRY_DELAYS_S = (60, 300, 1800, 7200, 43200)
    sender = WebhookSender()

    def enqueue(self, user_id: int, event: str, payload: dict) -> int:
        subscribed_webhooks = self.db.scalars(
            select(Webhook.id).where(Webhook.user_id == user_id, Webhook.events.any_() == event)
        ).all()
        for webhook_id in subscribed_webhooks:
            self.db.add(WebhookDelivery(webhook_id=webhook_id, payload={"event": event, **payload}))
        return len(subscribed_webhooks)

    def deliver_due(self) -> None:
        with httpx.Client(timeout=self.sender.TIMEOUT_S) as client:
            while self.deliver_next(client):
                pass

    def deliver_next(self, client: httpx.Client) -> bool:
        next_due_delivery = (
            select(WebhookDelivery)
            .where(
                WebhookDelivery.status == "pending",
                WebhookDelivery.next_attempt_at <= func.now(),
            )
            .order_by(WebhookDelivery.id)
            .limit(1)
            .with_for_update(skip_locked=True, of=WebhookDelivery)
        )
        delivery = self.db.scalar(next_due_delivery)
        if delivery is None:
            return False
        error = self.sender.send(client, delivery.webhook.url, delivery.webhook.secret, delivery.payload)
        delivery.attempts += 1
        delivery.status, retry_delay_s = self.outcome(error, delivery.attempts)
        delivery.last_error = error
        delivery.next_attempt_at = func.now() + timedelta(seconds=retry_delay_s)
        self.db.commit()
        log.info("webhook %s", delivery.status, extra={"delivery_id": delivery.id})
        return True

    def outcome(self, error: str | None, attempts: int) -> tuple[str, int]:
        if error is None:
            return "delivered", 0
        if attempts > len(self.RETRY_DELAYS_S):
            return "failed", 0
        return "pending", self.RETRY_DELAYS_S[attempts - 1]
