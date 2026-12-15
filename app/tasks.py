from uuid import UUID

from celery import Celery

from app.config import REDIS_URL
from app.db import session, setup_logging
from app.services.accounts import Accounts
from app.services.processing import RecordingProcessor
from app.services.recordings import Recordings
from app.services.training import TrainingJobs, TrainingRunner
from app.services.webhooks import WebhookOutbox

setup_logging()
celery = Celery("eeg", broker=REDIS_URL)
celery.conf.update(
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    worker_hijack_root_logger=False,
    task_send_sent_event=True,
    task_routes={
        "app.tasks.deliver_webhooks": {"queue": "webhooks"},
        "app.tasks.train_model": {"queue": "gpu"},
    },
    beat_schedule={
        "deliver-webhooks": {"task": "app.tasks.deliver_webhooks", "schedule": 30},
        "requeue-stuck": {"task": "app.tasks.requeue_stuck", "schedule": 60},
        "purge-expired": {"task": "app.tasks.purge_expired", "schedule": 3600},
    },
)


@celery.task
def process_recording(recording_id: str) -> None:
    with session() as db:
        webhooks_queued = RecordingProcessor(db).process(UUID(recording_id))
    if webhooks_queued:
        deliver_webhooks.delay()


@celery.task
def deliver_webhooks() -> None:
    with session() as db:
        WebhookOutbox(db).deliver_due()


@celery.task
def requeue_stuck() -> None:
    with session() as db:
        for recording_id in RecordingProcessor(db).requeue_stuck():
            process_recording.delay(str(recording_id))
        for job_id in TrainingJobs(db).requeue_stuck():
            train_model.delay(str(job_id))


@celery.task
def purge_expired() -> None:
    with session() as db:
        Recordings(db).purge_expired()
        Accounts(db).purge_expired_sessions()


@celery.task
def train_model(job_id: str) -> None:
    with session() as db:
        TrainingRunner(db).run(UUID(job_id))
