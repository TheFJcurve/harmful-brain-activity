import argparse
import getpass
import sys

import mlflow
from alembic import command
from alembic.config import Config

from app import config
from app.db import connection
from app.services import keys, sessions, storage
from eeg.config import ROOT

parser = argparse.ArgumentParser(prog="python -m app.cli")
sub = parser.add_subparsers(dest="cmd", required=True)
sub.add_parser("init", help="apply migrations and create the S3 buckets")
create_key = sub.add_parser(
    "create-key", help="create a user if needed and print a new API key"
)
create_key.add_argument("email")
create_key.add_argument(
    "--days", type=int, default=config.API_KEY_DAYS, help="days until the key expires"
)
sub.add_parser(
    "revoke-key", help="revoke a key by its prefix (eeg_<prefix>_...)"
).add_argument("prefix")
sub.add_parser(
    "set-password", help="create a user if needed and set their viewer password (read from stdin if piped)"
).add_argument("email")
sub.add_parser(
    "promote", help=f"register a run's model and mark it @{config.MODEL_ALIAS}"
).add_argument("run_id")
args = parser.parse_args()
if hasattr(args, "email"):
    args.email = args.email.strip().lower()  # login lowercases too

if args.cmd == "init":
    command.upgrade(Config(str(ROOT / "alembic.ini")), "head")
    with connection() as db:
        if not db.execute(
            "SELECT 1 FROM pg_database WHERE datname = 'mlflow'"
        ).fetchone():
            db.execute("CREATE DATABASE mlflow")
    storage.ensure_bucket(config.UPLOAD_BUCKET)
    storage.ensure_bucket(config.MLFLOW_BUCKET)
elif args.cmd == "create-key":
    with connection() as db:
        key, expires_at = keys.create_api_key(db, args.email, args.days)
        print(key)
        print(f"expires {expires_at:%Y-%m-%d %H:%M %Z}", file=sys.stderr)
elif args.cmd == "revoke-key":
    with connection() as db:
        raise SystemExit(
            0
            if keys.revoke_api_key(db, args.prefix)
            else "no active key with that prefix"
        )
elif args.cmd == "set-password":
    password = getpass.getpass() if sys.stdin.isatty() else sys.stdin.readline().rstrip("\n")
    with connection() as db:
        try:
            sessions.set_password(db, args.email, password)
        except ValueError as e:
            raise SystemExit(str(e)) from e
elif args.cmd == "promote":
    version = mlflow.register_model(
        f"runs:/{args.run_id}/model", config.MODEL_NAME
    ).version
    mlflow.MlflowClient().set_registered_model_alias(
        config.MODEL_NAME, config.MODEL_ALIAS, version
    )
    print(f"{config.MODEL_NAME} version {version} is now @{config.MODEL_ALIAS}")
