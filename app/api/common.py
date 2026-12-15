import logging
from dataclasses import dataclass
from typing import Annotated
from uuid import UUID

from celery import Task
from fastapi import Depends, Query, Security
from sqlalchemy.orm import Session

from app import config
from app.db import session
from app.openapi import api_key_header, session_cookie
from app.services.accounts import Accounts
from app.services.base import Pagination
from app.services.errors import Forbidden, Unauthorized
from app.services.keys import ApiKeys
from app.services.limits import limiter

log = logging.getLogger(__name__)

COOKIE_FLAGS = {"httponly": True, "secure": True, "samesite": "strict"}


def _db():
    with session() as db:
        yield db


DB = Annotated[Session, Depends(_db, scope="function")]


@dataclass(frozen=True)
class Principal:
    user_id: int
    session: str | None = None

    @classmethod
    def authenticate(
        cls,
        db: DB,
        x_api_key: Annotated[str | None, Security(api_key_header)] = None,
        session: Annotated[str | None, Security(session_cookie)] = None,
    ) -> "Principal":
        x_api_key, session = x_api_key or "", session or ""
        if x_api_key:
            user_id = ApiKeys(db).user_for(x_api_key)
        else:
            user_id = Accounts(db).user_for(session) if session else None
        if user_id is None:
            raise Unauthorized("missing, invalid or expired X-API-Key or login")
        if parts := ApiKeys.split(x_api_key):
            limiter.check("key", parts[0], config.REQUESTS_PER_MINUTE_PER_KEY, 60)
        limiter.check("user", user_id, config.REQUESTS_PER_MINUTE_PER_USER, 60)
        return cls(user_id, None if x_api_key else session)


@dataclass(frozen=True)
class ViewerSession(Principal):
    session: str = ""

    @classmethod
    def require(cls, principal: Annotated[Principal, Depends(Principal.authenticate)]) -> "ViewerSession":
        if principal.session is None:
            raise Forbidden("log in to the viewer to manage your account")
        return cls(principal.user_id, principal.session)


User = Annotated[Principal, Depends(Principal.authenticate)]
Viewer = Annotated[ViewerSession, Depends(ViewerSession.require)]


@dataclass(frozen=True)
class AdminSession(ViewerSession):
    @classmethod
    def require_admin(cls, db: DB, viewer: Viewer) -> "AdminSession":
        if not Accounts(db).is_admin(viewer.user_id):
            raise Forbidden("only admins can train and promote models")
        return cls(viewer.user_id, viewer.session)


Admin = Annotated[AdminSession, Depends(AdminSession.require_admin)]


def pagination(
    page: Annotated[int, Query(ge=1, le=config.MAX_PAGE, description="Page number, starting at 1.")] = 1,
    page_size: Annotated[int, Query(ge=1, le=config.MAX_PAGE_SIZE, description="Items per page.")] = config.PAGE_SIZE,
) -> Pagination:
    return Pagination(page, page_size)


Paging = Annotated[Pagination, Depends(pagination)]


def enqueue(task: Task, item_id: UUID, field: str) -> None:
    try:
        task.delay(str(item_id))
    except Exception:
        log.exception("could not enqueue the task, so requeue_stuck will resend it", extra={field: item_id})
