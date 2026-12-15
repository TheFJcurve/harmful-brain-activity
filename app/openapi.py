from typing import Literal
from uuid import UUID

from fastapi.security import APIKeyCookie, APIKeyHeader
from pydantic import BaseModel

from app import config

SESSION_COOKIE = "__Host-eeg_session"

DESCRIPTION = f"""
Upload a 19-electrode EEG recording and get, for every 50 s window at a 10 s stride, the probability of each of six
patterns: seizure, LPD, GPD, LRDA, GRDA and other.

**Authentication.** Scripts send an API key in the `X-API-Key` header. The viewer uses a login session cookie;
account management (keys, password, sessions, deleting the account) needs that session, so a leaked API key cannot
mint new keys. Requests that write with the session cookie must carry the viewer's `Origin`.

**Errors** always look like `{{"detail": "human-readable reason"}}`, except request validation errors (422), which
list each invalid field.

**Lists are paginated.** Pass `page` (from 1) and `page_size` (default {config.PAGE_SIZE}, at most {config.MAX_PAGE_SIZE}). The response
is `{{"items": [...], "page": 1, "page_size": {config.PAGE_SIZE}, "total": 250}}`; keep requesting pages while `page × page_size < total`.

**Webhooks.** Register a URL to be told when a recording finishes. Each delivery is signed; see the Webhooks section
for the payload and how to verify the `X-EEG-Signature` header.
"""

RECORDINGS = "Recordings"
WEBHOOKS = "Webhooks"
SESSION = "Session"
ACCOUNT = "Account"
KEYS = "API Keys"
ADMIN = "Admin"

TAGS = [
    {"name": RECORDINGS, "description": "Upload recordings and read their predictions and signal."},
    {"name": WEBHOOKS, "description": "URLs that are told when a recording completes or fails."},
    {"name": SESSION, "description": "Log the viewer in and out."},
    {"name": ACCOUNT, "description": "Profile, password, other sessions and deleting the account."},
    {"name": KEYS, "description": "API keys for scripts. Managed from a viewer session only."},
    {"name": ADMIN, "description": "Train models and choose which one scores uploads. Admin viewer sessions only."},
]

api_key_header = APIKeyHeader(
    name="X-API-Key",
    scheme_name="ApiKey",
    description="An API key, `eeg_<prefix>_<secret>`, created in the viewer's Account page.",
    auto_error=False,
)
session_cookie = APIKeyCookie(
    name=SESSION_COOKIE,
    scheme_name="ViewerSession",
    description="Set by `POST /v1/session`. Writes must also send `Origin` equal to the viewer's address.",
    auto_error=False,
)


class ErrorOut(BaseModel):
    detail: str


ERROR_MEANINGS = {
    401: "No API key or login, or it is invalid, revoked or expired.",
    403: "Authenticated, but not allowed: this needs a viewer session, an admin, or the viewer's Origin.",
    404: "Not found, or it belongs to another user.",
    409: "The request conflicts with the current state, such as predictions that are not ready yet.",
    413: f"The upload is larger than {config.MAX_UPLOAD_BYTES // 2**20} MB.",
    429: "Too many requests. Wait for the number of seconds in `Retry-After`.",
}


def errors(*status_codes: int) -> dict:
    return {
        status_code: {"model": ErrorOut, "description": ERROR_MEANINGS[status_code]} for status_code in status_codes
    }


SIGNATURE = """
Every delivery is a JSON `POST` with the header `X-EEG-Signature: t=<unix seconds>,v1=<hex digest>`, where the
digest is `HMAC-SHA256(webhook secret, "<t>." + raw request body)`. Recompute it over the raw bytes, compare in
constant time, and reject timestamps more than a few minutes old. Failed deliveries are retried after 1 minute,
5 minutes, 30 minutes, 2 hours and 12 hours. Answer with any 2xx status to acknowledge.
"""


class RecordingEvent(BaseModel):
    event: Literal["recording.completed", "recording.failed"]
    recording_id: UUID
    status: Literal["completed", "failed"]
    error: str | None


def callout(kind: str, text: str) -> str:
    return f"> [!{kind}]\n> {text}"


EITHER_CREDENTIAL = callout("NOTE", "Accepts an API key in `X-API-Key` or a viewer login.")
VIEWER_ONLY = callout(
    "IMPORTANT",
    "Needs a viewer login. API keys get 403, so a leaked key cannot manage the account or mint new keys.",
)
ADMIN_ONLY = callout("IMPORTANT", "Needs a viewer login by an admin. API keys and other users get 403.")
BROWSER_ORIGIN = callout(
    "NOTE", "When sent with the session cookie, the request must carry the viewer's `Origin`, or it gets 403."
)
PAGINATED = callout(
    "TIP",
    f"Paginated with `page` (from 1) and `page_size` (default {config.PAGE_SIZE}, at most {config.MAX_PAGE_SIZE}). "
    "Read `total` to know when to stop.",
)
OWN_ONLY = callout("NOTE", "You only ever see your own data. Another user's id answers 404, as if it did not exist.")


def paragraphs(*parts: str) -> str:
    return "\n\n".join(parts)


ROUTES = {
    "login": (
        SESSION,
        "Log in to the viewer",
        paragraphs(
            "Checks the email and password and sets the `__Host-eeg_session` cookie: HttpOnly, Secure, "
            f"SameSite=Strict, valid for {config.SESSION_DAYS} days.",
            "There is no sign-up; an administrator creates accounts. A wrong email and a wrong password get the "
            "same 401.",
            BROWSER_ORIGIN,
            callout(
                "WARNING",
                f"At most {config.LOGINS_PER_15_MINUTES} attempts per 15 minutes for one email from one address. "
                "Then 429 with `Retry-After`.",
            ),
        ),
        (401, 403, 429),
    ),
    "logout": (
        SESSION,
        "Log out",
        paragraphs("Ends this session and clears the cookie. Succeeds even if you were not logged in.", BROWSER_ORIGIN),
        (403,),
    ),
    "get_me": (
        ACCOUNT,
        "Your profile",
        paragraphs(
            "Your email, when the account was created, how many viewer sessions are active and whether you are an "
            "admin.",
            EITHER_CREDENTIAL,
        ),
        (401, 429),
    ),
    "change_password": (
        ACCOUNT,
        "Change your password",
        paragraphs(
            "Checks your current password, then sets the new one.",
            VIEWER_ONLY,
            callout("WARNING", "Every other session is signed out. API keys keep working; revoke them separately."),
        ),
        (401, 403, 429),
    ),
    "logout_others": (
        ACCOUNT,
        "Sign out your other sessions",
        paragraphs(
            "Ends every viewer session except this one, for example after using a shared computer.", VIEWER_ONLY
        ),
        (401, 403, 429),
    ),
    "delete_account": (
        ACCOUNT,
        "Delete your account",
        paragraphs(
            "Confirms your password, then deletes every recording with its stored signal and predictions, your API "
            "keys, webhooks and sessions, and finally the account.",
            VIEWER_ONLY,
            callout("CAUTION", "This cannot be undone. Nothing is kept for recovery."),
        ),
        (401, 403, 429),
    ),
    "list_keys": (
        KEYS,
        "List your API keys",
        paragraphs(
            "Newest first, including revoked and expired keys. Only the prefix is shown; the secret is never "
            "stored, so it cannot be shown again.",
            VIEWER_ONLY,
            PAGINATED,
        ),
        (401, 403, 429),
    ),
    "create_key": (
        KEYS,
        "Create an API key",
        paragraphs(
            f"Creates a key of the form `eeg_<prefix>_<secret>` that expires after `days` (default "
            f"{config.API_KEY_DAYS}, at most 365). At most {config.MAX_API_KEYS} active keys.",
            VIEWER_ONLY,
            callout("WARNING", "The full key is in this response only. Store it now; it cannot be shown again."),
        ),
        (401, 403, 429),
    ),
    "revoke_key": (
        KEYS,
        "Revoke an API key",
        paragraphs("The key stops working immediately. Identify it by its prefix.", VIEWER_ONLY),
        (401, 403, 404, 429),
    ),
    "list_recordings": (
        RECORDINGS,
        "List your recordings",
        paragraphs(
            "Newest first. `status` is `queued`, `running`, `completed` or `failed`; failed recordings say why in "
            "`error`. `top_class` and `top_confidence` are the strongest finding in any window.",
            EITHER_CREDENTIAL,
            PAGINATED,
        ),
        (401, 429),
    ),
    "upload_recording": (
        RECORDINGS,
        "Upload a recording",
        paragraphs(
            "Multipart upload in the field `file`: a Kaggle-layout Parquet file or an EDF file with the 19 standard "
            f"10-20 electrodes, between 50 s and 4 h long, at most {config.MAX_UPLOAD_BYTES // 2**20} MB.",
            "Optionally send a `label` form field (up to 100 characters) to name the recording; otherwise it is "
            "shown by its upload date. The original filename is never stored.",
            "The file is checked immediately and rejected with 422 and the reason if it is unusable. Scoring runs in "
            "the background: poll the recording, or register a webhook to be told when it is done.",
            EITHER_CREDENTIAL,
            callout("WARNING", "Labels are stored as plain text. Don't put patient names or record numbers in them."),
            callout(
                "WARNING",
                f"Limits per user: {config.UPLOADS_PER_HOUR} uploads an hour, "
                f"{config.UPLOAD_BYTES_PER_DAY // 2**30} GB a day and {config.MAX_ACTIVE_RECORDINGS} recordings "
                "waiting or scoring at once.",
            ),
            callout("NOTE", f"Recordings are deleted automatically after {config.RETENTION_DAYS} days."),
        ),
        (401, 413, 429),
    ),
    "rename_recording": (
        RECORDINGS,
        "Rename a recording",
        paragraphs(
            "Sets the recording's `label` (up to 100 characters). Send `null` or an empty string to clear it, and "
            "the recording is shown by its upload date again.",
            EITHER_CREDENTIAL,
            callout("WARNING", "Labels are stored as plain text. Don't put patient names or record numbers in them."),
        ),
        (401, 404, 429),
    ),
    "get_recording": (
        RECORDINGS,
        "Get a recording's status",
        paragraphs(
            "Poll this after uploading until `status` is `completed` or `failed`. Every few seconds is plenty.",
            EITHER_CREDENTIAL,
            OWN_ONLY,
        ),
        (401, 404, 429),
    ),
    "delete_recording": (
        RECORDINGS,
        "Delete a recording",
        paragraphs(
            "Deletes the stored signal, features and predictions.",
            EITHER_CREDENTIAL,
            callout("CAUTION", "This cannot be undone."),
        ),
        (401, 404, 429),
    ),
    "get_predictions": (
        RECORDINGS,
        "Get class probabilities per window",
        paragraphs(
            "One item per 50 s window, every 10 s, in time order: `window_start_s` and a probability for each of "
            "seizure, LPD, GPD, LRDA, GRDA and other. They sum to 1. `model_version` names the model that scored "
            "the recording.",
            EITHER_CREDENTIAL,
            PAGINATED,
            callout("NOTE", "Answers 409 until the recording is `completed`."),
            callout(
                "IMPORTANT",
                "These are model estimates of how experts would vote, not a diagnosis. Review the signal.",
            ),
        ),
        (401, 404, 409, 429),
    ),
    "get_signal": (
        RECORDINGS,
        "Get the signal for a time range",
        paragraphs(
            "The signal in µV between `start_s` and `end_s`, min/max downsampled to about `points` samples per "
            f"channel (at most {config.MAX_SIGNAL_POINTS}), so peaks survive downsampling.",
            "`montage=referential` (the default) returns the 19 electrodes. `montage=bipolar` returns the 18 "
            "double-banana derivations, such as `Fp1-F7`. `chains` groups the channels in reading order: left "
            "temporal, left parasagittal, midline, right parasagittal, right temporal.",
            EITHER_CREDENTIAL,
            OWN_ONLY,
        ),
        (401, 404, 429),
    ),
    "create_webhook": (
        WEBHOOKS,
        "Register a webhook",
        paragraphs(
            "Choose which events to receive: `recording.completed`, `recording.failed` or both. See the Webhooks "
            "section below for the payload and how to verify the signature.",
            EITHER_CREDENTIAL,
            callout(
                "NOTE",
                f"The URL must be HTTPS or HTTP and resolve to a public address. At most {config.MAX_WEBHOOKS} "
                "webhooks per user.",
            ),
            callout("WARNING", "The signing secret is in this response only. Store it now; it cannot be shown again."),
        ),
        (401, 429),
    ),
    "list_webhooks": (
        WEBHOOKS,
        "List your webhooks",
        paragraphs(
            "Oldest first. Secrets are never shown here. `last_delivery` is the newest delivery attempt: "
            "`delivered`, `pending` (waiting for a retry at `next_attempt_at`) or `failed` after the last retry, with "
            "the receiver's error in `last_error`.",
            EITHER_CREDENTIAL,
            PAGINATED,
        ),
        (401, 429),
    ),
    "delete_webhook": (
        WEBHOOKS,
        "Delete a webhook",
        paragraphs("Stops all future deliveries, including pending retries.", EITHER_CREDENTIAL),
        (401, 404, 429),
    ),
    "start_training": (
        ADMIN,
        "Start a training run",
        paragraphs(
            "Trains `lightgbm` or `mlp` on the training patients on the GPU worker, scores it on the validation "
            "patients and registers it as a new model version. Follow it with the training job list.",
            ADMIN_ONLY,
            callout("NOTE", "One run at a time: a second request while one is waiting or running gets 409."),
            callout("TIP", "A new version never scores uploads until you promote it."),
        ),
        (401, 403, 409, 429),
    ),
    "list_training_jobs": (
        ADMIN,
        "List training jobs",
        paragraphs(
            "Newest first, with status, the MLflow run, the model version it produced, or the error.",
            ADMIN_ONLY,
            PAGINATED,
        ),
        (401, 403, 429),
    ),
    "list_models": (
        ADMIN,
        "List model versions",
        paragraphs(
            "Newest first, with validation KL divergence (lower is better), the feature version and which version "
            "scores uploads (`is_production`).",
            ADMIN_ONLY,
            PAGINATED,
        ),
        (401, 403, 429),
    ),
    "promote_model": (
        ADMIN,
        "Use a model version for new uploads",
        paragraphs(
            "Makes this version score every upload from now on. Recordings already scored keep their predictions.",
            ADMIN_ONLY,
            callout(
                "WARNING",
                "Refused with 422 if the version was trained on a different feature version than the service computes.",
            ),
        ),
        (401, 403, 404, 429),
    ),
}


def doc(route: str) -> dict:
    tag, summary, description, status_codes = ROUTES[route]
    return {"tags": [tag], "summary": summary, "description": description, "responses": errors(*status_codes)}
