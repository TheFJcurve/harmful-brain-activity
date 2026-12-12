import os

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://eeg:eeg@localhost:5432/eeg")
REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")

S3_ENDPOINT = os.environ.get("S3_ENDPOINT", "http://localhost:8333")
S3_ACCESS_KEY = os.environ.get("S3_ACCESS_KEY", "eeg")
S3_SECRET_KEY = os.environ.get("S3_SECRET_KEY", "eeg-secret")
UPLOAD_BUCKET = "uploads"
MLFLOW_BUCKET = "mlflow"  # also in compose.yml (--artifacts-destination)

MODEL_NAME = "eeg-band-power"
MODEL_ALIAS = "production"

MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_MB", "500")) * 1024 * 1024
# Lets webhooks reach localhost/LAN addresses. Only for local development.
WEBHOOK_ALLOW_PRIVATE = os.environ.get("WEBHOOK_ALLOW_PRIVATE", "") == "1"
