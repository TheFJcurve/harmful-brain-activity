from typing import Annotated, Literal

from fastapi import APIRouter, Path
from pydantic import BaseModel

from app import tasks
from app.api.common import DB, Admin, Paging, enqueue
from app.openapi import doc
from app.schemas import ModelVersionOut, Page, TrainingJobOut
from app.services.training import MODEL_TYPES, ModelCatalog, TrainingJobs

router = APIRouter()


class TrainingIn(BaseModel):
    model_type: Literal[MODEL_TYPES]


@router.post("/v1/admin/training", status_code=202, **doc("start_training"))
def start_training(db: DB, admin: Admin, body: TrainingIn) -> TrainingJobOut:
    job = TrainingJobs(db).create(admin.user_id, body.model_type)
    db.commit()
    enqueue(tasks.train_model, job.id, "training_job_id")
    return job


@router.get("/v1/admin/training", **doc("list_training_jobs"))
def list_training_jobs(db: DB, admin: Admin, paging: Paging) -> Page[TrainingJobOut]:
    return TrainingJobs(db).recent(paging)


@router.get("/v1/admin/models", **doc("list_models"))
def list_models(admin: Admin, paging: Paging) -> Page[ModelVersionOut]:
    return ModelCatalog().versions(paging)


@router.post("/v1/admin/models/{version}/promote", **doc("promote_model"))
def promote_model(admin: Admin, version: Annotated[str, Path(pattern=r"^[0-9]+$")]) -> ModelVersionOut:
    return ModelCatalog().promote(version)
