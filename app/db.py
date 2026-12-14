import functools
import json
import logging
import sys

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.config import DATABASE_URL


class Database:
    def __init__(self, url: str):
        self.url = url

    @functools.cached_property
    def pool(self) -> ConnectionPool:
        return ConnectionPool(
            self.url,
            min_size=1,
            max_size=10,
            kwargs={"row_factory": dict_row, "autocommit": True},
            open=True,
        )

    def connection(self) -> psycopg.Connection:
        return self.pool.connection()


database = Database(DATABASE_URL)
connection = database.connection


class JsonFormatter(logging.Formatter):
    CONTEXT = ("recording_id", "delivery_id")

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        entry |= {
            k: str(getattr(record, k)) for k in self.CONTEXT if hasattr(record, k)
        }
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info)
        return json.dumps(entry)


def setup_logging() -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
