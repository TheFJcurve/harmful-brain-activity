import functools
import json
import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import DATABASE_URL


class Database:
    def __init__(self, url: str):
        self.url = url.replace("postgresql://", "postgresql+psycopg://", 1)

    @functools.cached_property
    def engine(self) -> Engine:
        return create_engine(self.url, pool_size=5, max_overflow=10, pool_pre_ping=True)

    @functools.cached_property
    def sessions(self) -> sessionmaker[Session]:
        return sessionmaker(self.engine, expire_on_commit=False)

    @contextmanager
    def session(self) -> Iterator[Session]:
        with self.sessions() as db:
            yield db
            db.commit()


database = Database(DATABASE_URL)
session = database.session


class JsonFormatter(logging.Formatter):
    CONTEXT = ("recording_id", "delivery_id")

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        entry |= {k: str(getattr(record, k)) for k in self.CONTEXT if hasattr(record, k)}
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info)
        return json.dumps(entry)


def setup_logging() -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
