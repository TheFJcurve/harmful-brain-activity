import hashlib
import secrets

from argon2 import PasswordHasher
from argon2.exceptions import VerificationError

from app import config
from app.services.base import Repository
from app.services.errors import Forbidden, Rejected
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
            return self.hasher.verify(
                password_hash or self.unknown_user_hash, password
            ) and bool(password_hash)
        except VerificationError:
            return False

    def ensure_user(self, email: str) -> int:
        return self.one(
            "INSERT INTO users (email) VALUES (%s) ON CONFLICT (email) DO UPDATE SET email = EXCLUDED.email RETURNING id",
            self.normalize(email),
        )["id"]

    def store_password(self, user_id: int, password: str) -> None:
        if len(password) < config.MIN_PASSWORD_LENGTH:
            raise Rejected(
                f"password must be at least {config.MIN_PASSWORD_LENGTH} characters"
            )
        self.execute(
            "UPDATE users SET password_hash = %s WHERE id = %s",
            self.hasher.hash(password),
            user_id,
        )

    def set_password(self, email: str, password: str) -> None:
        with self.db.transaction():
            user_id = self.ensure_user(email)
            self.store_password(user_id, password)
            self.execute("DELETE FROM sessions WHERE user_id = %s", user_id)

    def change_password(
        self, user_id: int, new_password: str, keep_session: str
    ) -> None:
        with self.db.transaction():
            self.store_password(user_id, new_password)
            self.logout_others(user_id, keep_session)

    def confirm_password(self, user_id: int, password: str) -> None:
        row = self.one("SELECT password_hash FROM users WHERE id = %s", user_id)
        if not self.verify(row["password_hash"], password):
            raise Forbidden("current password is wrong")

    def login(self, email: str, password: str) -> str | None:
        row = self.one(
            "SELECT id, password_hash FROM users WHERE email = %s",
            self.normalize(email),
        )
        if not self.verify(row and row["password_hash"], password):
            return None
        token = secrets.token_urlsafe(32)
        self.execute(
            "INSERT INTO sessions (token_sha256, user_id, expires_at) VALUES (%s, %s, now() + make_interval(days => %s))",
            self.digest(token), row["id"], config.SESSION_DAYS,
        )  # fmt: skip
        return token

    def user_for(self, token: str) -> int | None:
        row = self.one(
            "SELECT user_id FROM sessions WHERE token_sha256 = %s AND expires_at > now()",
            self.digest(token),
        )
        return row["user_id"] if row else None

    def profile(self, user_id: int) -> dict:
        return self.one(
            """SELECT email, created_at,
                      (SELECT count(*) FROM sessions s WHERE s.user_id = u.id AND expires_at > now()) AS sessions
               FROM users u WHERE id = %s""",
            user_id,
        )

    def logout(self, token: str) -> None:
        self.execute("DELETE FROM sessions WHERE token_sha256 = %s", self.digest(token))

    def logout_others(self, user_id: int, keep_session: str) -> None:
        self.execute(
            "DELETE FROM sessions WHERE user_id = %s AND token_sha256 <> %s",
            user_id,
            self.digest(keep_session),
        )

    def delete(self, user_id: int) -> None:
        Recordings(self.db).erase("user_id = %s", user_id)
        self.execute("DELETE FROM users WHERE id = %s", user_id)

    def purge_expired_sessions(self) -> None:
        self.execute("DELETE FROM sessions WHERE expires_at < now()")
