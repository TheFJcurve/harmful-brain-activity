import argparse
import getpass
import sys

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError

from app import config
from app.db import database, session
from app.services.accounts import Accounts
from app.services.errors import UserError
from app.services.keys import ApiKeys
from app.services.storage import ObjectStore
from app.services.training import ModelCatalog
from eeg.config import ROOT


class Cli:
    def __init__(self):
        self.parser = argparse.ArgumentParser(prog="python -m app.cli")
        commands = self.parser.add_subparsers(dest="command", required=True)
        commands.add_parser("init", help="apply migrations and create the S3 buckets")
        create_key = commands.add_parser("create-key", help="create a user if needed and print a new API key")
        create_key.add_argument("email")
        create_key.add_argument(
            "--days",
            type=int,
            default=config.API_KEY_DAYS,
            help="days until the key expires",
        )
        commands.add_parser("revoke-key", help="revoke a key by its prefix (eeg_<prefix>_...)").add_argument("prefix")
        commands.add_parser(
            "set-password",
            help="create a user if needed and set their viewer password (read from stdin if piped)",
        ).add_argument("email")
        commands.add_parser("promote", help=f"register a run's model and mark it @{config.MODEL_ALIAS}").add_argument(
            "run_id"
        )
        commands.add_parser("make-admin", help="let a user train and promote models").add_argument("email")

    def run(self, argv: list[str] | None = None) -> None:
        args = self.parser.parse_args(argv)
        try:
            getattr(self, args.command.replace("-", "_"))(args)
        except UserError as e:
            raise SystemExit(str(e)) from e

    def init(self, args) -> None:
        command.upgrade(Config(str(ROOT / "alembic.ini")), "head")
        self.ensure_mlflow_database()
        for bucket in (config.UPLOAD_BUCKET, config.MLFLOW_BUCKET):
            ObjectStore(bucket).ensure_bucket()

    @staticmethod
    def ensure_mlflow_database() -> None:
        try:
            create_engine(database.engine.url.set(database="mlflow")).connect().close()
        except OperationalError:
            with database.engine.connect().execution_options(isolation_level="AUTOCOMMIT") as server:
                server.execute(text("CREATE DATABASE mlflow"))

    def create_key(self, args) -> None:
        with session() as db:
            user_id = Accounts(db).ensure_user(args.email)
            api_key, full_key = ApiKeys(db).create(user_id, "cli", args.days)
        print(full_key)
        print(f"expires {api_key.expires_at:%Y-%m-%d %H:%M %Z}", file=sys.stderr)

    def revoke_key(self, args) -> None:
        with session() as db:
            ApiKeys(db).revoke(args.prefix)

    def set_password(self, args) -> None:
        password = getpass.getpass() if sys.stdin.isatty() else sys.stdin.readline().rstrip("\n")
        with session() as db:
            Accounts(db).set_password(args.email, password)

    def promote(self, args) -> None:
        catalog = ModelCatalog()
        version = catalog.promote(catalog.register(args.run_id))["version"]
        print(f"{config.MODEL_NAME} version {version} is now @{config.MODEL_ALIAS}")

    def make_admin(self, args) -> None:
        with session() as db:
            Accounts(db).make_admin(args.email)


if __name__ == "__main__":
    Cli().run()
