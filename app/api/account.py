from fastapi import APIRouter, Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app import config
from app.api.common import COOKIE_FLAGS, DB, Principal, User, Viewer
from app.openapi import SESSION_COOKIE, doc
from app.schemas import ProfileOut
from app.services.accounts import Accounts
from app.services.limits import limiter

router = APIRouter()


class PasswordIn(BaseModel):
    current_password: str = Field(max_length=1024)
    new_password: str = Field(max_length=1024)


class ConfirmIn(BaseModel):
    password: str = Field(max_length=1024)


def _confirm_password(db: Session, user: Principal, password: str) -> None:
    limiter.check("password", user.user_id, config.LOGINS_PER_15_MINUTES, 900)
    Accounts(db).confirm_password(user.user_id, password)


@router.get("/v1/me", **doc("get_me"))
def get_me(db: DB, user: User) -> ProfileOut:
    return Accounts(db).profile(user.user_id)


@router.put("/v1/me/password", status_code=204, **doc("change_password"))
def change_password(db: DB, user: Viewer, body: PasswordIn) -> None:
    _confirm_password(db, user, body.current_password)
    Accounts(db).change_password(user.user_id, body.new_password, user.session)


@router.delete("/v1/me/sessions", status_code=204, **doc("logout_others"))
def logout_others(db: DB, user: Viewer) -> None:
    Accounts(db).logout_others(user.user_id, user.session)


@router.post("/v1/me/delete", status_code=204, **doc("delete_account"))
def delete_account(db: DB, user: Viewer, body: ConfirmIn, response: Response) -> None:
    _confirm_password(db, user, body.password)
    Accounts(db).delete(user.user_id)
    response.delete_cookie(SESSION_COOKIE, **COOKIE_FLAGS)
