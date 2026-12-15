from fastapi import APIRouter
from pydantic import BaseModel, Field

from app import config
from app.api.common import DB, Paging, Viewer
from app.openapi import doc
from app.schemas import ApiKeyOut, NewApiKey, Page
from app.services.keys import ApiKeys

router = APIRouter()


class KeyIn(BaseModel):
    name: str = Field(default="", max_length=100)
    days: int = Field(default=config.API_KEY_DAYS, ge=1, le=365)


@router.get("/v1/keys", **doc("list_keys"))
def list_keys(db: DB, user: Viewer, paging: Paging) -> Page[ApiKeyOut]:
    return ApiKeys(db).for_user(user.user_id, paging)


@router.post("/v1/keys", status_code=201, **doc("create_key"))
def create_key(db: DB, user: Viewer, body: KeyIn) -> NewApiKey:
    api_key, full_key = ApiKeys(db).create(user.user_id, body.name.strip(), body.days)
    stored_fields = ApiKeyOut.model_validate(api_key).model_dump()
    return NewApiKey(key=full_key, **stored_fields)


@router.delete("/v1/keys/{prefix}", status_code=204, **doc("revoke_key"))
def revoke_key(db: DB, user: Viewer, prefix: str) -> None:
    ApiKeys(db).revoke(prefix, user.user_id)
