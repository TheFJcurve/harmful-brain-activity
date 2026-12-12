from uuid import UUID

from celery import Celery

from app import services
from app.config import REDIS_URL
from app.db import connection, setup_logging

setup_logging()
celery = Celery("eeg", broker=REDIS_URL)
celery.conf.update(
    task_acks_late=True,  # a task is removed from Redis only once it finishes,
    task_reject_on_worker_lost=True,  # so a killed worker's task is redelivered
    worker_prefetch_multiplier=1,
    worker_hijack_root_logger=False,
    task_send_sent_event=True,  # for celery-exporter
    beat_schedule={
        "deliver-webhooks": {"task": "app.tasks.deliver_webhooks", "schedule": 30},
        "requeue-stuck": {"task": "app.tasks.requeue_stuck", "schedule": 60},
    },
)


@celery.task
def process_recording(recording_id: str) -> None:
    with connection() as db:
        services.process_recording(db, UUID(recording_id))
    deliver_webhooks.delay()


@celery.task
def deliver_webhooks() -> None:
    with connection() as db:
        services.deliver_due(db)


@celery.task
def requeue_stuck() -> None:
    with connection() as db:
        for recording_id in services.requeue_stuck(db):
            process_recording.delay(str(recording_id))
