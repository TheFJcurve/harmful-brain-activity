import psycopg


class Repository:
    def __init__(self, db: psycopg.Connection):
        self.db = db

    def execute(self, sql: str, *params) -> psycopg.Cursor:
        return self.db.execute(sql, params)

    def one(self, sql: str, *params) -> dict | None:
        return self.execute(sql, *params).fetchone()

    def all(self, sql: str, *params) -> list[dict]:
        return self.execute(sql, *params).fetchall()

    def count(self, sql: str, *params) -> int:
        return self.one(f"SELECT count(*) AS n FROM ({sql}) AS counted", *params)["n"]

    def changed(self, sql: str, *params) -> bool:
        return self.execute(sql, *params).rowcount == 1
