# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

An entry for the Kaggle competition [HMS – Harmful Brain Activity Classification](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification), growing into a service. It predicts the distribution of expert votes over 6 classes (seizure, LPD, GPD, LRDA, GRDA, other) for 50-second EEG windows, from band-power features per brain region, with LightGBM.

The agreed target architecture is "Design B": FastAPI + a shared `services/` layer, Celery on Redis, Postgres + TimescaleDB, MinIO, MLflow, API keys + user logins, signed webhooks, and a React + uPlot viewer. It is built in vertical slices, and **Slices 1 (features, split, LightGBM baseline), 2 (ingest service) and 3 (viewer) exist now**. The full plan, with decisions and verification steps per slice, is at `~/.claude/plans/i-wish-to-do-iterative-codd-of-5910b396-9c92-4727-bb20-d9008b273493.md`.

## Commands

```bash
./make [-r]                          # venv + requirements + download/extract data into data/
python -m eeg.dataset                # write splits.csv (once) + data/features_v<N>.parquet
python -m eeg.train                  # train LightGBM on train, early-stop/report on val, log to MLflow
python -m eeg.train --sharpness 0    # same without confidence weighting (ablation)
python -m eeg.train --evaluate-test RUN_ID   # test KL for a run; refuses a second time
pytest                               # synthetic-data tests, no download needed
pytest tests/test_features.py::test_10hz_sine_lands_in_alpha   # single test
mlflow ui --backend-store-uri sqlite:///mlflow.db
docker compose -f compose.yml -f compose.dev.yml up -d --build   # stack in test mode (plain compose.yml = production)
cd web && npm run build                                          # type-check + build the viewer
EEG_API_URL=https://eeg.tail.sargun.ca pytest tests/test_e2e.py  # end to end; needs a promoted model
```

- `make` is a **bash script**, not a Makefile. Run it as `./make`. It skips the download once `data/.complete` exists, so after extracting by hand, `touch data/.complete`.
- Use the repo's `venv/` (Python 3.12). The system `python` is 3.14, and `tensorflow~=2.18.0` needs ≤ 3.12.
- `numpy` is pinned to 1.26 for TensorFlow, so `pyarrow` must stay below 20, because pyarrow 20+ needs NumPy 2.
- The kaggle package needs `six` but doesn't declare it. For a uv tool install, use `uv tool install kaggle --with six`.
- Set `MLFLOW_DISABLE_AGENT_HINT=1` to silence MLflow's startup hint.

## Architecture (Slice 1)

- `eeg/features.py` is the single feature implementation. Training uses it now, and the service's featurize task will use it later.
  - `clean()` maps the 19 electrodes to the 18-derivation double banana, then band-pass and notch filters the **whole recording once**.
  - `recording_features(recording_df, offsets_seconds)` slices 50 s windows from the cleaned signal and calls `window_features`, which is vectorised over windows.
  - Output column order is `FEATURE_NAMES` (534). This includes `center_*` band powers on the central 10 s, which is the span the experts labelled.
  - Any change to the numbers must bump `FEATURE_VERSION`, which names the feature file and is checked by `--evaluate-test`.
- `eeg/dataset.py`:
  - `make_splits` assigns each **patient** to train/val/test (70/15/15), stratified by their majority-vote class. `splits.csv` is committed and must never be regenerated.
  - `build_features` reads each `train_eegs/<eeg_id>.parquet` once, in a process pool.
  - `load(splits)` joins features with the splits.
- `eeg/train.py` handles soft labels with a hard-label objective. `expand` duplicates each row once per voted class, weighted by its vote share, so multiclass log loss equals cross-entropy against the vote distribution. `kl_divergence` is the competition metric. `dataset.confidence_weight` scales each window by e^(sharpness × min(votes,20)/20 × agreement), normalised to mean 1. It is applied to both the training set and the early-stopping validation set. The `val_kl_weighted` metric always uses the default sharpness, so runs stay comparable. The MLflow store is `sqlite:///mlflow.db`, with artifacts in `mlruns/`, both gitignored.
- The test split is read only by `--evaluate-test`. Don't use it for tuning.

`EEG_Research/` is an exploratory notebook with its own sample files. Spectrograms in `data/*_spectrograms/` are unused.

## Architecture (Slice 2)

- `app/services/` holds all service logic as plain functions taking a psycopg connection, one module per area: `keys`, `recordings` (store, read, delete, purge), `processing` (featurize, score, finish), `webhooks`, `limits` and `storage` (S3 client, AES-GCM). `api.py` (FastAPI) and `tasks.py` (Celery) are thin wrappers, so new endpoints and tasks call it rather than duplicating SQL.
- The pool uses **autocommit**, so `with db.transaction()` is a real transaction. Group writes that must land together inside one.
- `process_recording` looks up the `@production` model first (an MLflow outage raises, so the row stays `queued`), then claims the recording (`queued`, or `running` but untouched for 10 min → `running`). It featurizes 50 s windows at a 10 s stride with `eeg.features`, scores (a model with a different `feature_version` is refused), then `_finish` sets the status and queues `webhook_deliveries` rows in the same transaction. Inserts use `ON CONFLICT DO NOTHING`, and beat's `requeue_stuck` re-sends lost or abandoned jobs, so duplicates are harmless.
- Uploads are parsed and validated in the API by `app/ingest.py` (Parquet in the Kaggle layout, or EDF). Header sizes are checked before decoding. Only the canonical signal is stored: float32 (19, n) at 200 Hz in µV, `np.save`'d and AES-GCM encrypted with the recording id as associated data (`storage.encrypt`, key `DATA_KEY`). The worker only decrypts and loads it, and never parses user files. `InvalidUpload` messages go back to the uploader as 422.
- `ProcessingError` messages are shown to the uploader. Any other exception becomes a generic "internal error", and the traceback is logged only.
- Webhooks use an outbox: `deliver_due` locks one due row at a time (`FOR UPDATE SKIP LOCKED`), and beat retries every 30 s. `check_webhook_url` blocks non-HTTP and non-public addresses, unless `WEBHOOK_ALLOW_PRIVATE=1`, which only `compose.dev.yml` sets.
- API keys are `eeg_<prefix>_<secret>`. Only an HMAC-SHA256 of the secret, keyed with `API_KEY_PEPPER`, is stored. Lookup goes by `prefix`, the primary key. Keys expire (`expires_at`, 90 days by default).
- Rate limits are fixed-window counters in Redis (`limits.over_limit`), applied in `api._user` (per key and per user) and on upload. The values live in `app/config.py`.
- Retention: beat runs `purge_expired` hourly and deletes recordings older than `RETENTION_DAYS`, including their S3 objects. `DELETE /v1/recordings/{id}` does the same for one recording.
- Schema changes go in a new `migrations/versions/` file. `python -m app.cli init` (the `init` Compose service) applies them and creates the buckets.
- psycopg_pool's `max_size` defaults to `min_size`. A request can hold two connections (the key check and the route), so keep `max_size` well above 1.
- SeaweedFS replaces MinIO, because the `minio/minio` image is no longer published.
- Networks: `eeg_internal`, `eeg_proxy` and `eeg_monitoring` are `internal: true`. Only `eeg_egress` reaches the internet, and only the `webhooks` worker (queue `webhooks`) is on it. It holds no `API_KEY_PEPPER` or `DATA_KEY`. App containers are `read_only`, with `cap_drop: ALL`. Nginx Proxy Manager joins `eeg_proxy` and Prometheus joins `eeg_monitoring`, both from `~/self-hosting`. No host ports are published.

## Architecture (Slice 3: viewer)

- The viewer (`web/`, React + uPlot, no router or state library) is built in the Dockerfile's `web` stage and served by the API as static files at `/`, so it is same-origin with `/v1`.
- Logins: `services/sessions.py`. argon2id passwords on `users.password_hash`, set only via `cli set-password`. Sessions are random tokens, stored as SHA-256 in `sessions`. Unknown emails still run a hash, to equalise timing.
- `api._auth` accepts the `eeg_session` cookie for GET, and for writes only when `Origin` equals `config.PUBLIC_ORIGIN`. This is the CSRF defence: `*.tail.sargun.ca` subdomains are same-site, so SameSite=Strict alone wouldn't stop a sibling site. The viewer's dev proxy rewrites `Origin` to match.
- `User` = an API key or a session. `Session` = a viewer login only. Account management (keys, password, sessions, deleting the account) uses `Session`, so a leaked API key can't mint keys or lock the owner out.
- `recordings.delete_user` deletes the user row (cascading to everything else) and then their S3 objects.
- No Timescale signal tables (a deliberate change from the plan): `/signal` decrypts the S3 object (`recordings.load_signal`, LRU-cached for 2 recordings in the API process) and `recordings.signal_view` min/max-downsamples it. This keeps one encrypted copy of the medical data.
- A CSP (`default-src 'self'`) is set on every response by `api.security_headers`, so the viewer must not load third-party scripts or styles.
