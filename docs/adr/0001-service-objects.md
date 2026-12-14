# ADR-0001: Service layer as objects

**Status:** Accepted
**Date:** 2026-12-14
**Deciders:** Sargun

## Context

`app/services/` grew as module-level functions that each take a psycopg connection and repeat the same patterns:
- `db.execute(...).fetchone()`, then `rowcount == 1`, then a `count(*)` check.
- Encryption, S3 and `np.save` handled separately in three places.
- Errors shown to users raised as `ValueError`, `InvalidUpload` or `ProcessingError`, each mapped to an HTTP status by hand in the routes.

The upload parsers are two long functions that share their length and value checks.

The owner wants an object-oriented codebase with inheritance where it fits, readable without comments.

## Decision

Turn the service layer into classes, with inheritance where there is real shared behaviour. Leave framework entry points and numeric code as functions.

| Where | Classes |
|---|---|
| `services/base.py` | `Repository` holds the connection and the `one` / `all` / `count` / `changed` helpers. `ApiKeys`, `Accounts`, `Recordings`, `Webhooks`, `WebhookOutbox` and `RecordingProcessor` inherit from it. |
| `services/errors.py` | `UserError` carries an HTTP status. `InvalidUpload`, `ProcessingError`, `Rejected`, `Forbidden` and `Conflict` subclass it. One FastAPI exception handler maps all of them to responses. |
| `services/storage.py` | `ObjectStore` (S3) is subclassed by `EncryptedStore` (AES-GCM, with the object key as associated data), which is subclassed by `SignalStore` (save, load and view of float32 arrays, with a small cache). |
| `ingest.py` | `UploadFormat` is an abstract template: `matches`, `read`, then shared validation. `ParquetFormat` and `EdfFormat` subclass it. `parse_upload` picks the first format that matches. |
| `services/limits.py` | `RateLimiter` |
| `services/webhooks.py` | `WebhookSender` checks the URL, signs and sends. |
| `services/processing.py` | `ModelRegistry` finds the `@production` model. `RecordingProcessor` claims, featurizes, scores and finishes a recording. |
| `api.py` | `Principal` (a user id, plus a session token or none) replaces the bare tuple. |

## Options considered

### A: Classes for stateful services, functions elsewhere (chosen)

| Dimension | Assessment |
|---|---|
| Complexity | Medium: one base class and one error hierarchy |
| Readability | Higher: SQL helpers and error mapping live in one place |
| Team familiarity | High: a common repository pattern |

**Pros:**
- Removes repeated SQL plumbing and the `try/except → HTTPException` blocks in routes.
- Upload formats are pluggable.
- Encryption can't be skipped, because the store class does it.

**Cons:** a larger diff, and tests change their imports.

### B: Everything a class, including Celery tasks, routes, features and the React UI

**Pros:** uniform.

**Cons:** it fights the frameworks. Celery and FastAPI register decorated functions. React's model is function components and hooks. `eeg/features.py` is vectorised NumPy over arrays, which reads best as pure functions.

### C: Keep module functions

**Pros:** smallest change.

**Cons:** the duplication stays, and it doesn't meet the owner's goal.

## Consequences

- **Easier:**
  - A new table gets a `Repository` subclass.
  - A new upload format gets an `UploadFormat` subclass.
  - A new user-facing error gets a `UserError` subclass with its status.
- **Harder:** finding a function by module name. Callers now write `Recordings(db).delete(...)`.
- **Revisit:** if `eeg/train.py` grows more model types, a `Trainer` base class with LightGBM and NN subclasses (Slice 4).

## Action items

1. [x] Make the refactor above, and remove comments and docstrings that the code makes obvious.
2. [x] Rename the session cookie to `__Host-eeg_session`, from the security review.
3. [ ] Revisit `eeg/train.py` when the NN model lands.
