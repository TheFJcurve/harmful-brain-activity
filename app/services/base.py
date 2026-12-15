from dataclasses import dataclass

from sqlalchemy import Select, func, select
from sqlalchemy.orm import Session

from app import config


@dataclass(frozen=True)
class Pagination:
    page: int = 1
    page_size: int = config.PAGE_SIZE

    @property
    def offset(self) -> int:
        return (self.page - 1) * self.page_size

    def result(self, items: list, total: int) -> dict:
        return {"items": items, "page": self.page, "page_size": self.page_size, "total": total}

    def of_list(self, items: list) -> dict:
        return self.result(items[self.offset : self.offset + self.page_size], len(items))


FIRST_PAGE = Pagination()


class Repository:
    def __init__(self, db: Session):
        self.db = db

    def page(self, query: Select, pagination: Pagination) -> dict:
        total = self.db.scalar(select(func.count()).select_from(query.order_by(None).subquery()))
        items = self.db.scalars(query.offset(pagination.offset).limit(pagination.page_size)).all()
        return pagination.result(items, total)
