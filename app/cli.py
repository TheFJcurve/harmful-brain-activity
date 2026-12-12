import argparse

import mlflow
from alembic import command
from alembic.config import Config

from app import config, services
from app.db import connection
from eeg.config import ROOT

parser = argparse.ArgumentParser(prog="python -m app.cli")
sub = parser.add_subparsers(dest="cmd", required=True)
sub.add_parser("init", help="apply migrations and create the S3 buckets")
sub.add_parser("create-key", help="create a user if needed and print a new API key").add_argument("email")
sub.add_parser("revoke-key", help="revoke a key by its prefix (eeg_<prefix>_...)").add_argument("prefix")
sub.add_parser("promote", help=f"register a run's model and mark it @{config.MODEL_ALIAS}").add_argument("run_id")
args = parser.parse_args()

if args.cmd == "init":
    command.upgrade(Config(str(ROOT / "alembic.ini")), "head")
    with connection() as db:
        if not db.execute("SELECT 1 FROM pg_database WHERE datname = 'mlflow'").fetchone():
            db.execute("CREATE DATABASE mlflow")
    services.ensure_bucket(config.UPLOAD_BUCKET)
    services.ensure_bucket(config.MLFLOW_BUCKET)
elif args.cmd == "create-key":
    with connection() as db:
        print(services.create_api_key(db, args.email))
elif args.cmd == "revoke-key":
    with connection() as db:
        raise SystemExit(0 if services.revoke_api_key(db, args.prefix) else "no active key with that prefix")
elif args.cmd == "promote":
    version = mlflow.register_model(f"runs:/{args.run_id}/model", config.MODEL_NAME).version
    mlflow.MlflowClient().set_registered_model_alias(config.MODEL_NAME, config.MODEL_ALIAS, version)
    print(f"{config.MODEL_NAME} version {version} is now @{config.MODEL_ALIAS}")
