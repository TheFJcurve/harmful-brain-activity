from typing import Annotated

from fastapi import APIRouter, Cookie, Request, Response
from pydantic import BaseModel, Field

from app import config
from app.api.common import COOKIE_FLAGS, DB
from app.openapi import SESSION_COOKIE, doc
from app.services.accounts import Accounts
from app.services.errors import Unauthorized
from app.services.limits import limiter

router = APIRouter()

SessionCookie = Annotated[str, Cookie(alias=SESSION_COOKIE, include_in_schema=False)]


class LoginIn(BaseModel):
    email: str = Field(max_length=320)
    password: str = Field(max_length=1024)


@router.post("/v1/session", status_code=204, **doc("login"))
def login(db: DB, request: Request, body: LoginIn, response: Response) -> None:
    client = request.client.host if request.client else "unknown"
    limiter.check("login-client", client, config.LOGINS_PER_15_MINUTES * 5, 900)
    limiter.check(
        "login",
        f"{Accounts.normalize(body.email)}:{client}",
        config.LOGINS_PER_15_MINUTES,
        900,
    )
    token = Accounts(db).login(body.email, body.password)
    if token is None:
        raise Unauthorized("wrong email or password")
    response.set_cookie(SESSION_COOKIE, token, max_age=config.SESSION_DAYS * 86400, **COOKIE_FLAGS)


@router.delete("/v1/session", status_code=204, **doc("logout"))
def logout(db: DB, response: Response, session: SessionCookie = "") -> None:
    if session:
        Accounts(db).logout(session)
    response.delete_cookie(SESSION_COOKIE, **COOKIE_FLAGS)
