from uuid import UUID

from celery import Celery

from app.config import REDIS_URL
from app.db import connection, setup_logging
from app.services import processing, recordings, sessions, webhooks

setup_logging()
celery = Celery("eeg", broker=REDIS_URL)
celery.conf.update(
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    worker_hijack_root_logger=False,
    task_send_sent_event=True,
    task_routes={"app.tasks.deliver_webhooks": {"queue": "webhooks"}},
    beat_schedule={
        "deliver-webhooks": {"task": "app.tasks.deliver_webhooks", "schedule": 30},
        "requeue-stuck": {"task": "app.tasks.requeue_stuck", "schedule": 60},
        "purge-expired": {"task": "app.tasks.purge_expired", "schedule": 3600},
    },
)


@celery.task
def process_recording(recording_id: str) -> None:
    with connection() as db:
        processing.process_recording(db, UUID(recording_id))
    deliver_webhooks.delay()


@celery.task
def deliver_webhooks() -> None:
    with connection() as db:
        webhooks.deliver_due(db)


@celery.task
def requeue_stuck() -> None:
    with connection() as db:
        for recording_id in processing.requeue_stuck(db):
            process_recording.delay(str(recording_id))


@celery.task
def purge_expired() -> None:
    with connection() as db:
        recordings.purge_expired(db)
        sessions.purge_expired(db)
