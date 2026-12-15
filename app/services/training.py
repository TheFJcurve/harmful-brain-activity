import logging
from datetime import UTC, datetime, timedelta
from uuid import UUID

import mlflow
from sqlalchemy import ColumnElement, and_, func, or_, select, update

from app import config
from app.models import TrainingJob
from app.services.base import FIRST_PAGE, Pagination, Repository
from app.services.errors import Conflict, NotFound, ProcessingError, Rejected
from eeg.features import FEATURE_VERSION

log = logging.getLogger(__name__)

MODEL_TYPES = ("lightgbm", "mlp")


def abandoned_training() -> ColumnElement[bool]:
    return and_(
        TrainingJob.status == "running",
        TrainingJob.updated_at < func.now() - timedelta(hours=3),
    )


class ModelCatalog:
    def client(self) -> mlflow.MlflowClient:
        return mlflow.MlflowClient()

    def production_version(self) -> str | None:
        try:
            return self.client().get_model_version_by_alias(config.MODEL_NAME, config.MODEL_ALIAS).version
        except mlflow.exceptions.MlflowException:
            return None

    def describe(self, model_version, production_version: str | None) -> dict:
        run = self.client().get_run(model_version.run_id)
        return {
            "version": model_version.version,
            "run_id": model_version.run_id,
            "model_type": run.data.params.get("model_type", "lightgbm"),
            "feature_version": run.data.params.get("feature_version"),
            "val_kl": run.data.metrics.get("val_kl"),
            "val_kl_10plus_votes": run.data.metrics.get("val_kl_10plus_votes"),
            "created_at": model_version.creation_timestamp / 1000,
            "is_production": model_version.version == production_version,
        }

    def versions(self, pagination: Pagination = FIRST_PAGE) -> dict:
        production_version = self.production_version()
        versions = self.client().search_model_versions(f"name='{config.MODEL_NAME}'")
        newest_first = sorted(versions, key=lambda v: int(v.version), reverse=True)
        return pagination.of_list([self.describe(v, production_version) for v in newest_first])

    def register(self, run_id: str) -> str:
        return mlflow.register_model(f"runs:/{run_id}/model", config.MODEL_NAME).version

    def promote(self, version: str) -> dict:
        client = self.client()
        try:
            model_version = client.get_model_version(config.MODEL_NAME, version)
        except mlflow.exceptions.MlflowException as e:
            raise NotFound(f"model version {version} does not exist") from e
        trained_on = client.get_run(model_version.run_id).data.params.get("feature_version")
        if trained_on != FEATURE_VERSION:
            raise Rejected(
                f"model version {version} was trained on feature version {trained_on}; "
                f"the service computes version {FEATURE_VERSION}"
            )
        client.set_registered_model_alias(config.MODEL_NAME, config.MODEL_ALIAS, version)
        log.info("model version %s promoted to @%s", version, config.MODEL_ALIAS)
        return self.describe(model_version, version)


class TrainingJobs(Repository):
    def create(self, requested_by: int, model_type: str) -> TrainingJob:
        if model_type not in MODEL_TYPES:
            raise Rejected(f"model_type must be one of {', '.join(MODEL_TYPES)}")
        active = self.db.scalar(
            select(func.count()).where(TrainingJob.status.in_(("queued", "running")), ~abandoned_training())
        )
        if active:
            raise Conflict("a training job is already queued or running")
        job = TrainingJob(requested_by=requested_by, model_type=model_type)
        self.db.add(job)
        self.db.flush()
        return job

    def recent(self, pagination: Pagination = FIRST_PAGE) -> dict:
        return self.page(select(TrainingJob).order_by(TrainingJob.created_at.desc()), pagination)

    def get(self, job_id: UUID) -> TrainingJob:
        job = self.db.get(TrainingJob, job_id)
        if job is None:
            raise NotFound("training job not found")
        return job

    def requeue_stuck(self) -> list[UUID]:
        queued_but_never_picked_up = and_(
            TrainingJob.status == "queued",
            TrainingJob.updated_at < func.now() - timedelta(minutes=5),
        )
        requeue = (
            update(TrainingJob)
            .where(or_(queued_but_never_picked_up, abandoned_training()))
            .values(status="queued", updated_at=func.now())
            .returning(TrainingJob.id)
            .execution_options(synchronize_session=False)
        )
        stuck_ids = self.db.scalars(requeue).all()
        self.db.commit()
        return stuck_ids


class TrainingRunner(Repository):
    catalog = ModelCatalog()

    def run(self, job_id: UUID) -> None:
        job = self.claim(job_id)
        if job is None:
            return
        try:
            run_id, version = self.train(job.model_type)
        except ProcessingError as e:
            self.finish(job, error=str(e))
        except Exception:
            log.exception("training failed unexpectedly", extra={"training_job_id": job_id})
            self.finish(job, error="internal error while training; see the trainer logs")
        else:
            self.finish(job, run_id=run_id, version=version)

    def claim(self, job_id: UUID) -> TrainingJob | None:
        claim = (
            update(TrainingJob)
            .where(TrainingJob.id == job_id, or_(TrainingJob.status == "queued", abandoned_training()))
            .values(status="running", updated_at=func.now())
            .execution_options(synchronize_session=False)
        )
        claimed = self.db.execute(claim).rowcount == 1
        self.db.commit()
        return self.db.get(TrainingJob, job_id) if claimed else None

    def train(self, model_type: str) -> tuple[str, str]:
        from eeg.dataset import FEATURES_PARQUET
        from eeg.train import TRAINERS

        if not FEATURES_PARQUET.exists():
            raise ProcessingError(f"{FEATURES_PARQUET.name} is missing; build it with python -m eeg.dataset")
        run_id = TRAINERS[model_type]().run()
        return run_id, self.catalog.register(run_id)

    def finish(
        self, job: TrainingJob, run_id: str | None = None, version: str | None = None, error: str | None = None
    ) -> None:
        self.db.refresh(job)
        job.status = "failed" if error else "completed"
        job.mlflow_run_id = run_id
        job.model_version = version
        job.error = error
        job.updated_at = datetime.now(UTC)
        self.db.commit()
        log.info("training job %s", job.status, extra={"training_job_id": job.id})
