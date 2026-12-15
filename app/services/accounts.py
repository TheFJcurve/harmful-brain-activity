import hashlib
import secrets
from datetime import UTC, datetime, timedelta

from argon2 import PasswordHasher
from argon2.exceptions import VerificationError
from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert

from app import config
from app.models import LoginSession, Recording, User
from app.services.base import Repository
from app.services.errors import Forbidden, NotFound, Rejected
from app.services.recordings import Recordings


class Accounts(Repository):
    hasher = PasswordHasher()
    unknown_user_hash = hasher.hash(secrets.token_urlsafe(16))

    @staticmethod
    def normalize(email: str) -> str:
        return email.strip().lower()

    @staticmethod
    def digest(token: str) -> bytes:
        return hashlib.sha256(token.encode()).digest()

    def verify(self, password_hash: str | None, password: str) -> bool:
        try:
            return self.hasher.verify(password_hash or self.unknown_user_hash, password) and bool(password_hash)
        except VerificationError:
            return False

    def ensure_user(self, email: str) -> int:
        email = self.normalize(email)
        upsert = (
            insert(User).values(email=email).on_conflict_do_update(index_elements=[User.email], set_={"email": email})
        )
        return self.db.scalar(upsert.returning(User.id))

    def make_admin(self, email: str) -> None:
        user = self.db.scalar(select(User).where(User.email == self.normalize(email)))
        if user is None:
            raise NotFound(f"no user with email {email}")
        user.is_admin = True

    def is_admin(self, user_id: int) -> bool:
        return bool(self.db.scalar(select(User.is_admin).where(User.id == user_id)))

    def store_password(self, user_id: int, password: str) -> None:
        if len(password) < config.MIN_PASSWORD_LENGTH:
            raise Rejected(f"password must be at least {config.MIN_PASSWORD_LENGTH} characters")
        self.db.get(User, user_id).password_hash = self.hasher.hash(password)

    def set_password(self, email: str, password: str) -> None:
        user_id = self.ensure_user(email)
        self.store_password(user_id, password)
        self.db.execute(delete(LoginSession).where(LoginSession.user_id == user_id))

    def change_password(self, user_id: int, new_password: str, keep_session: str) -> None:
        self.store_password(user_id, new_password)
        self.logout_others(user_id, keep_session)

    def confirm_password(self, user_id: int, password: str) -> None:
        if not self.verify(self.db.get(User, user_id).password_hash, password):
            raise Forbidden("current password is wrong")

    def login(self, email: str, password: str) -> str | None:
        user = self.db.scalar(select(User).where(User.email == self.normalize(email)))
        if not self.verify(user and user.password_hash, password):
            return None
        token = secrets.token_urlsafe(32)
        expires_at = datetime.now(UTC) + timedelta(days=config.SESSION_DAYS)
        self.db.add(LoginSession(token_sha256=self.digest(token), user_id=user.id, expires_at=expires_at))
        return token

    def user_for(self, token: str) -> int | None:
        return self.db.scalar(
            select(LoginSession.user_id).where(
                LoginSession.token_sha256 == self.digest(token),
                LoginSession.expires_at > func.now(),
            )
        )

    def profile(self, user_id: int) -> dict:
        user = self.db.get(User, user_id)
        sessions = self.db.scalar(
            select(func.count()).where(LoginSession.user_id == user_id, LoginSession.expires_at > func.now())
        )
        return {
            "email": user.email,
            "created_at": user.created_at,
            "sessions": sessions,
            "is_admin": user.is_admin,
        }

    def logout(self, token: str) -> None:
        self.db.execute(delete(LoginSession).where(LoginSession.token_sha256 == self.digest(token)))

    def logout_others(self, user_id: int, keep_session: str) -> None:
        self.db.execute(
            delete(LoginSession).where(
                LoginSession.user_id == user_id,
                LoginSession.token_sha256 != self.digest(keep_session),
            )
        )

    def delete(self, user_id: int) -> None:
        Recordings(self.db).erase(Recording.user_id == user_id)
        self.db.execute(delete(User).where(User.id == user_id))

    def purge_expired_sessions(self) -> None:
        self.db.execute(delete(LoginSession).where(LoginSession.expires_at < func.now()))
