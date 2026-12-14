import os

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://eeg:eeg@localhost:5432/eeg")
REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")

S3_ENDPOINT = os.environ.get("S3_ENDPOINT", "http://localhost:8333")
S3_ACCESS_KEY = os.environ.get("S3_ACCESS_KEY", "eeg")
S3_SECRET_KEY = os.environ.get("S3_SECRET_KEY", "eeg-secret")
UPLOAD_BUCKET = "uploads"
MLFLOW_BUCKET = "mlflow"

MODEL_NAME = "eeg-band-power"
MODEL_ALIAS = "production"

API_KEY_PEPPER = os.environ.get("API_KEY_PEPPER", "")
DATA_KEY = os.environ.get("DATA_KEY", "")

API_KEY_DAYS = 90
RETENTION_DAYS = 30
MAX_UPLOAD_BYTES = 100 * 1024 * 1024

REQUESTS_PER_MINUTE_PER_KEY = 60
REQUESTS_PER_MINUTE_PER_USER = 120
UPLOADS_PER_HOUR = 20
UPLOAD_BYTES_PER_DAY = 1024 * 1024 * 1024
MAX_ACTIVE_RECORDINGS = 3
MAX_WEBHOOKS = 5
MAX_API_KEYS = 10

SESSION_DAYS = 14
MIN_PASSWORD_LENGTH = 12
LOGINS_PER_15_MINUTES = 10
MAX_SIGNAL_POINTS = 5000

# The viewer's origin: the session cookie may write only when a request comes from here.
PUBLIC_ORIGIN = os.environ.get("PUBLIC_ORIGIN", "https://eeg.tail.sargun.ca")

WEBHOOK_ALLOW_PRIVATE = os.environ.get("WEBHOOK_ALLOW_PRIVATE", "") == "1"
