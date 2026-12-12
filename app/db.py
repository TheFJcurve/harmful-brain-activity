import functools
import json
import logging
import sys

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.config import DATABASE_URL


@functools.cache
def pool() -> ConnectionPool:
    """One pool per process, created lazily so forked Celery workers get their own. Autocommit, so
    `with db.transaction()` is always a real transaction, never a savepoint inside an implicit one."""
    return ConnectionPool(DATABASE_URL, min_size=1, max_size=10, kwargs={"row_factory": dict_row, "autocommit": True}, open=True)


def connection() -> psycopg.Connection:
    return pool().connection()


class JsonFormatter(logging.Formatter):
    """One JSON object per line, for Loki. Ids go in the line, not in labels."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {"time": self.formatTime(record), "level": record.levelname, "logger": record.name, "msg": record.getMessage()}
        entry |= {k: str(getattr(record, k)) for k in ("recording_id", "delivery_id") if hasattr(record, k)}
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info)
        return json.dumps(entry)


def setup_logging() -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
