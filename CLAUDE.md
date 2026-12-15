# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

An entry for the Kaggle competition [HMS – Harmful Brain Activity Classification](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification), growing into a service. It predicts the distribution of expert votes over 6 classes (seizure, LPD, GPD, LRDA, GRDA, other) for 50-second EEG windows, from band-power features per brain region, with LightGBM.

The agreed target architecture is "Design B": FastAPI + a shared `services/` layer, Celery on Redis, Postgres + TimescaleDB, MinIO, MLflow, API keys + user logins, signed webhooks, and a React + uPlot viewer. It is built in vertical slices, and **Slices 1 (features, split, LightGBM baseline), 2 (ingest service), 3 (viewer), 4 (MLP, training and promotion from the app) and 5 (viewer redesign: light and dark themes, double-banana traces, phone layout) exist now**. The full plan, with decisions and verification steps per slice, is at `~/.claude/plans/i-wish-to-do-iterative-codd-of-5910b396-9c92-4727-bb20-d9008b273493.md`.

When a change alters behaviour, numbers or structure, update the slide deck `docs/slides/index.html` (one self-contained HTML file, screenshots in `docs/slides/assets/`) and the project entry in `../personal-portfolio/projects.md` (add a Changelog line).

## Commands

```bash
./make [-r]                          # venv + requirements + download/extract data into data/
python -m eeg.dataset                # write splits.csv (once) + data/features_v<N>.parquet
python -m eeg.train                  # train LightGBM on train, early-stop/report on val, log to MLflow
python -m eeg.train --sharpness 0    # same without confidence weighting (ablation)
python -m eeg.train --model mlp      # the Keras MLP on the same features
python -m eeg.train --evaluate-test RUN_ID   # test KL for a run; refuses a second time
pytest                               # synthetic-data tests, no download needed
pytest tests/test_features.py::test_10hz_sine_lands_in_alpha   # single test
mlflow ui --backend-store-uri sqlite:///mlflow.db
docker compose -f compose.yml -f compose.dev.yml up -d --build   # stack in test mode (plain compose.yml = production)
cd web && npm run build                                          # type-check + build the viewer
cd web && npm test                                               # node --test on web/src/*.test.ts
EEG_API_URL=https://eeg.tail.sargun.ca pytest tests/test_e2e.py  # end to end; needs a promoted model
docker compose exec worker python -m app.cli make-admin EMAIL   # let a user train and promote models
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

- `app/services/` holds all service logic as classes (see `docs/adr/0001-service-objects.md`), one module per area. `api/` (FastAPI) and `tasks.py` (Celery) are thin wrappers, so new endpoints and tasks call a service rather than duplicating SQL. `app/api/` has one router per area (`session`, `account`, `keys`, `recordings`, `webhooks` with the documented webhook events, `admin`, and `site` for middleware, `/healthz`, `/docs` and the viewer files); anything two of them need (the `DB` session, `Principal`/`User`/`Viewer`/`Admin`, `Paging`, `COOKIE_FLAGS`, `enqueue`) lives in `api/common.py`. `api/__init__.py` builds `app` and includes the routers; `uvicorn app.api:app` is unchanged.
  - Repositories subclass `base.Repository(db)`, which holds a SQLAlchemy `Session`: `ApiKeys`, `Accounts`, `Recordings`, `Webhooks`, `WebhookOutbox`, `RecordingProcessor`. They query through the ORM models in `app/models.py`; no raw SQL strings in app code (the CLI's `CREATE DATABASE mlflow` is the one exception, since it has no ORM form).
  - The API returns Pydantic schemas from `app/schemas.py` (`from_attributes`), never ORM objects, so `secret_hmac`, `password_hash` and webhook secrets can't leak. `NewApiKey`/`NewWebhook` carry the secret once, at creation.
  - Errors subclass `errors.UserError`, which carries `status_code` (and `headers`). One FastAPI handler turns them into responses, and `Cli.run` into `SystemExit`.
  - Storage: `ObjectStore` → `EncryptedStore` (AES-GCM) → `SignalStore` (module singleton `signals`). Rate limits: `limits.limiter.check`.
- `db.session()` yields one `Session` and commits on a clean exit (rolls back on an exception). The API's `_db` dependency uses `scope="function"`, so the commit happens before the response is sent. Long jobs (`RecordingProcessor`, `WebhookOutbox.deliver_next`) call `db.commit()` after each step that must be visible to other processes. Schema changes: edit `app/models.py`, then `alembic revision --autogenerate`; `alembic check` must report no differences.
- `RecordingProcessor.process` looks up the `@production` model first (an MLflow outage raises, so the row stays `queued`), then claims the recording (`queued`, or `running` but untouched for 10 min → `running`). It featurizes 50 s windows at a 10 s stride with `eeg.features`, scores (a model with a different `feature_version` is refused), then `finish` sets the status and queues `webhook_deliveries` rows in the same transaction. Inserts use `ON CONFLICT DO NOTHING`, and beat's `requeue_stuck` re-sends lost or abandoned jobs, so duplicates are harmless.
- `recordings.top_class` / `top_confidence` hold the single strongest class probability in any window, set by `RecordingProcessor.score` (migration 0006 backfilled older rows) and shown in the viewer's recordings rail.
- Uploads are parsed and validated in the API by `app/ingest.py`: `UploadFormat` subclasses `ParquetFormat` (Kaggle layout) and `EdfFormat`. Header sizes are checked before decoding. Only the canonical signal is stored: float32 (19, n) at 200 Hz in µV, `np.save`'d and AES-GCM encrypted with the recording id as associated data (key `DATA_KEY`). The worker only decrypts and loads it, and never parses user files. `InvalidUpload` messages go back to the uploader as 422.
- `ProcessingError` messages are shown to the uploader. Any other exception becomes a generic "internal error", and the traceback is logged only.
- Webhooks use an outbox: `WebhookOutbox.deliver_due` locks one due row at a time (`FOR UPDATE SKIP LOCKED`), and beat retries every 30 s. `WebhookSender.check_url` blocks non-HTTP and non-public addresses, unless `WEBHOOK_ALLOW_PRIVATE=1`, which only `compose.dev.yml` sets.
- API keys are `eeg_<prefix>_<secret>`. Only an HMAC-SHA256 of the secret, keyed with `API_KEY_PEPPER`, is stored. Lookup goes by `prefix`, the primary key. Keys expire (`expires_at`, 90 days by default).
- Rate limits are fixed-window counters in Redis, applied in `Principal.authenticate` (per key and per user), on upload, and on login (per client IP and per email+IP; uvicorn trusts `X-Forwarded-For` because only the proxy network reaches it). The values live in `app/config.py`.
- Retention: beat runs `purge_expired` hourly and deletes recordings older than `RETENTION_DAYS`, including their S3 objects. `DELETE /v1/recordings/{id}` does the same for one recording.
- Schema changes go in a new `migrations/versions/` file. `python -m app.cli init` (the `init` Compose service) applies them and creates the buckets.
- Auth and the route share one Session per request (`Principal.authenticate` depends on `DB`), so its connection is held for the whole request, uploads included. The engine pool is `pool_size=5, max_overflow=10`.
- SeaweedFS replaces MinIO, because the `minio/minio` image is no longer published.
- Networks: `eeg_internal`, `eeg_proxy` and `eeg_monitoring` are `internal: true`. Only `eeg_egress` reaches the internet, and only the `webhooks` worker (queue `webhooks`) is on it. It holds no `API_KEY_PEPPER` or `DATA_KEY`. App containers are `read_only`, with `cap_drop: ALL`. Nginx Proxy Manager joins `eeg_proxy` and Prometheus joins `eeg_monitoring`, both from `~/self-hosting`. No host ports are published.

## Architecture (Slice 3: viewer)

- The viewer (`web/`, React + uPlot, no router or state library) is built in the Dockerfile's `web` stage and served by the API as static files at `/`, so it is same-origin with `/v1`. `web/src/api.ts`'s `ApiClient` fires a signed-out event on any 401, which sends the app back to the login screen.
- Logins: `services/accounts.py`. argon2id passwords on `users.password_hash`, set only via `cli set-password`. Emails are normalised by `Accounts.normalize` (migration 0005 lowercased existing rows). Sessions are random tokens, stored as SHA-256 in `sessions`. Unknown emails still run a hash, to equalise timing.
- The session cookie is `__Host-eeg_session`. The API's `browser_writes_need_the_viewer_origin` middleware rejects any non-GET request that carries it, or that targets `/v1/session`, unless `Origin` equals `config.PUBLIC_ORIGIN`. This is the CSRF defence: `*.tail.sargun.ca` subdomains are same-site, so SameSite=Strict alone wouldn't stop a sibling site. The viewer's dev proxy rewrites `Origin` to match.
- `User` = an API key or a session (`Principal`). `Viewer` = a viewer login only (`ViewerSession`). Account management (keys, password, sessions, deleting the account) uses `Viewer`, so a leaked API key can't mint keys or lock the owner out.
- `Accounts.delete` erases the user's S3 objects and recording rows, then deletes the user row (cascading to everything else).
- No Timescale signal tables (a deliberate change from the plan): `/signal` decrypts the S3 object (`SignalStore.recently_viewed`, LRU-cached for 1 recording per API process; the worker uses the uncached `load`) and `SignalStore.downsample` min/max-downsamples it. This keeps one encrypted copy of the medical data.
- A CSP (`default-src 'self'`) is set on every response by `api/site.py` `security_headers` (`/docs` also allows `data:` images and fonts), so the viewer must not load third-party scripts or styles.

## Architecture (Slice 4: models, training, API reference)

- One model interface: every model is logged as an MLflow pyfunc `ClassProbabilityModel` (`eeg/models.py`: `LightGBMModel`, `MlpModel`) whose `predict` takes the `FEATURE_NAMES` DataFrame and returns (n, 6) probabilities in `CLASSES` order. `ModelRegistry` loads any of them with `mlflow.pyfunc.load_model`. Runs log `model_type` and `feature_version`.
- `eeg/train.py`: `Trainer.run()` loads train/val, logs params and metrics and the model; subclasses implement `fit`. `MlpTrainer` standardises inputs with train statistics, trains a 256-128 ReLU MLP with KL-divergence loss directly on the vote distribution (no row expansion), `confidence_weight` as sample weights, and early stopping on weighted val loss. TensorFlow is imported lazily so the API never loads it. Keras is pinned to 3.8 because newer releases need NumPy 2 to save models.
- Admins: `users.is_admin`, set only by `cli make-admin`. `AdminSession` (an admin `ViewerSession`) guards `/v1/admin/*`, so API keys can't train or promote.
- `app/services/training.py`: `TrainingJobs` (one queued/running job at a time, else 409), `TrainingRunner` (claims a job, runs the trainer, registers the run as a new model version, never promotes), `ModelCatalog` (lists versions, `promote` refuses a different `feature_version`; shared by the API and `cli promote`). Beat's `requeue_stuck` also resends lost or abandoned (3 h) training jobs.
- The `trainer` service is the Dockerfile's `trainer` stage (`tensorflow[and-cuda]`), Celery queue `gpu`, concurrency 1, with the GPU reserved and `data/` + `splits.csv` mounted read-only. It is on `eeg_internal` only and has no `DATA_KEY` or `API_KEY_PEPPER`. The `app` stage has `tensorflow-cpu` to serve MLP models.
- The viewer's Models page (admins only) lists versions with val KL, starts training and promotes.
- API reference: Scalar at `/docs`, self-hosted (`web/public/scalar/init.js` plus the standalone bundle copied into `web/dist/scalar/` by `npm run build`), with telemetry and the AI agent off. Swagger and ReDoc are disabled. Documentation text lives in `app/openapi.py`: security schemes (`ApiKey` header, `ViewerSession` cookie), tags, error responses (`errors(...)`) and the webhook events with the signature scheme.
- Every route is declared as `@app.get(path, **doc("route_name"))`: `doc()` looks the route up in `openapi.ROUTES` (tag, summary, description with callouts, error codes). A test requires a callout and a Title Case tag on every route. Callouts use GitHub alert syntax (`> [!NOTE]`), which Scalar renders.
- Lists are paginated: the `Paging` dependency (`page` up to `MAX_PAGE`, `page_size` default `PAGE_SIZE`=100, at most `MAX_PAGE_SIZE`=1000) gives a `Pagination`; repositories call `Repository.page(query, pagination)` and return `Page[T]`. The viewer reads every page with `ApiClient.all`/`allPages`.

## Architecture (Slice 5: viewer redesign)

- Design source: Figma file `R3ceTvWSJtOip7v6v6jsNp`, page "Synthesis" (desktop and phone frames, light and dark, plus the colour-scheme frame with contrast ratios). Tokens are CSS variables in `web/src/style.css`: `:root` is light, `[data-theme="dark"]` is dark, including the six `--class-*` colours, trace ink, grid and `--band-alpha`. Canvas code reads them with `display.token()` when a chart is built; charts rebuild on theme change (`useTheme`).
- `web/src/display.ts` sets `data-theme` before the first render (stored choice in `localStorage`, else `prefers-color-scheme`) and has `useNarrow()` (≤ 900 px). Narrow screens get a bottom tab bar, a recordings page instead of the rail, one electrode chain at a time, swipe paging and a thumb row; wide screens get the top bar and a 300 px recordings rail beside the viewer.
- Routes: `#/` and `#/recordings/<id>` (review; `#/` opens the newest), `#/recordings` (phone list), `#/account`, `#/webhooks`, `#/models` (admins).
- Traces use `/signal?montage=bipolar`: `SignalStore.downsample` subtracts the 18 double-banana pairs before min/max downsampling and returns `chains` (left temporal, left parasagittal, midline, right parasagittal, right temporal). The default stays `referential` (19 electrodes) for API clients.
- The finding band comes from `web/src/findings.ts` `findingRuns`: windows whose top class isn't "other" and is at least 0.5 shade their labelled central 10 s; neighbouring windows of one class merge, and the tag shows the run's peak. Tested by `web/src/findings.test.ts`.
- Recordings have an optional `label` (migration 0008), set at upload or by `PATCH /v1/recordings/{id}`. The uploaded filename is never stored, because EEG filenames often carry patient identifiers.
- The API reference is also shown in the app at `#/docs`, as an iframe of `/docs` (whose CSP has `frame-ancestors 'self'`; every other response keeps `'none'`). When framed, `web/public/scalar/init.js` mirrors Scalar's section into the app URL as `#/docs/<section>`, so links can be shared and a refresh keeps the place. On a theme change the iframe swaps Scalar's body class at once (it watches the app's `data-theme`; a message from the app's `Docs` component makes it re-check), puts the class back if Scalar changes it, and 250 ms later calls `updateConfiguration({forceDarkModeState})` so Scalar's own state agrees; the iframe never reloads. Responses other than `/assets/*` carry `Cache-Control: no-cache`, so a deploy reaches browsers on the next load. It copies Scalar's `.light-mode` variables onto `.dark-mode` blocks, because the request card is dark by design. The API client and Test Request buttons are hidden. Bump `init.js?v=N` in `DOCS_PAGE` (`app/api/site.py`) after editing it, and `favicon.svg?v=N` (in `web/index.html` and `DOCS_PAGE`) after editing the icon, because the proxy caches them (it even cached a 502 served during a restart).
- `WebhookOut.last_delivery` is the newest `webhook_deliveries` row per webhook (`Webhooks.latest_deliveries`, one `DISTINCT ON` query).

