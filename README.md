# Harmful Brain Activity

An entry for the Kaggle competition [HMS – Harmful Brain Activity Classification](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification). It predicts how experts would vote across six patterns (seizure, LPD, GPD, LRDA, GRDA, other) for 50-second EEG windows, using band-power features per brain region and a LightGBM model.

## Requirements

- **Python 3.10–3.12.** The code needs 3.10+, and TensorFlow 2.18 doesn't support newer than 3.12.
- A Kaggle account. You must have accepted the competition rules on the [competition page](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/rules).

## Setup

### 1. Kaggle API token

1. On Kaggle, go to **Settings → API** and create a new token.
2. Save it where the Kaggle CLI looks for it:
   - New-style token: save the token string to `~/.kaggle/access_token`.
   - Legacy `kaggle.json`: `mkdir -p ~/.kaggle && mv kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json`.

### 2. Environment and data

The quick way:

```bash
./make        # or ./make -r to delete the zip after extracting
```

`make` is a bash script, not a Makefile, so run it as `./make`. It does the following:

- Creates a `venv/` with `python3.12` if one exists, falling back to `python3.11`, then `python3`. Set `PYTHON=/path/to/python` to choose another interpreter. If a `.venv/` already exists, it uses that instead.
- Installs `requirements.txt`.
- Downloads the competition data and extracts it into `data/`. Once extraction finishes, it writes `data/.complete`, and later runs skip the download. If you extract the data by hand, run `touch data/.complete`.
- Stops with a message if the venv uses an unsupported Python version. Delete the venv and run again.

The manual way:

```bash
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
kaggle competitions download -c hms-harmful-brain-activity-classification
unzip hms-harmful-brain-activity-classification.zip -d data
```

> If you run the Kaggle CLI as a uv tool and see `ModuleNotFoundError: No module named 'six'`, reinstall it with `uv tool install kaggle --with six --force`.

## Running

```bash
source venv/bin/activate
python -m eeg.dataset                      # once: patient split + feature table (a few minutes)
python -m eeg.train                        # train LightGBM, report validation KL, log to MLflow
python -m eeg.train --sharpness 0          # same, without confidence weighting
python -m eeg.train --evaluate-test RUN_ID # final test score for one run (allowed once per run)
mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse runs at http://127.0.0.1:5000
```

- `eeg.dataset` writes `splits.csv` the first time and never overwrites it. It assigns every patient to train (70 %), validation (15 %) or test (15 %), so no patient's windows appear in two sets. The file is committed so the split never changes.
- The feature table is `data/features_v<N>.parquet`, one row per `train.csv` row with 534 features. Changing the feature code means bumping `FEATURE_VERSION` in `eeg/features.py`, which gives a new file name.
- Training uses only the train and validation patients. The test split is read only by `--evaluate-test`, which refuses to score the same run twice.

Run the tests with `pytest`. They use synthetic data, so no download is needed.

## How it works

Each 50-second window is turned into a "brain-wave decomposition" per region:

1. **Bipolar montage:** the 19 scalp electrodes become 18 derivations along the standard double-banana chains (left/right temporal, left/right parasagittal, central).
2. **Filtering:** 0.5–50 Hz band-pass plus a 60 Hz notch, applied once to the whole recording.
3. **Spectrum:** Welch power spectrum (2-second FFT segments, averaged).
4. **Features:**
   - log and relative power in the delta, theta, alpha, beta and gamma bands for every derivation
   - left/right asymmetry between mirrored derivations
   - theta/alpha, delta/alpha and slow/fast power ratios
   - coherence between region pairs, across and within hemispheres
   - log and relative band power of the central 10 seconds again on their own, since that is the part the experts labelled

A LightGBM model predicts the experts' vote distribution over the six classes. It is trained with soft labels and scored with KL divergence, the competition metric.

Windows are weighted by how much their votes can be trusted. A window's confidence is (number of votes, capped at 20, ÷ 20) × agreement, where agreement runs from 0 for an even split to 1 for a unanimous vote. Its weight is e^(3 × confidence), so a window with 20 unanimous votes counts about 20 times as much as one with a single vote or an even split. Validation reports KL on all windows, confidence-weighted, and on windows with 10+ votes.

## Service

The trained model is served by a Docker Compose stack: a FastAPI API, Celery workers on Redis, Postgres (TimescaleDB image), SeaweedFS as the S3 store for uploads and MLflow artifacts, and an MLflow server.

No container publishes a host port. Every service sits on the internal network `eeg_internal`, which has no internet access. Only `eeg-api` and `eeg-mlflow` are reachable from outside the stack, through Nginx Proxy Manager on `eeg_proxy` (at https://eeg.tail.sargun.ca and https://mlflow.tail.sargun.ca). Prometheus scrapes `eeg-api:8000` and `eeg-celery-exporter:9808` over `eeg_monitoring`. Only `eeg-webhooks` can reach the internet (through `eeg_egress`), to send webhooks, and it holds no keys and never reads recordings. App containers run read-only, with all Linux capabilities dropped. Data lives in `./postgres_data` and `./seaweedfs_data`.

Secrets come from `.env`: copy `.env.example` and fill every value. Generate the passwords and `API_KEY_PEPPER` with `python3 -c "import secrets; print(secrets.token_hex(24))"`, and `DATA_KEY` with `python3 -c "import secrets, base64; print(base64.b64encode(secrets.token_bytes(32)).decode())"`. Set `PUBLIC_ORIGIN` only if the viewer moves off `https://eeg.tail.sargun.ca`. Compose refuses to start without the secrets. Back up `.env`: without `DATA_KEY` the stored recordings can't be decrypted, and changing `API_KEY_PEPPER` invalidates every API key.

```bash
docker compose up -d --build
docker compose -f compose.yml -f compose.dev.yml up -d  # test mode: webhooks may reach this machine
MLFLOW_TRACKING_URI=https://mlflow.tail.sargun.ca python -m eeg.train   # train into the server
docker exec eeg-worker python -m app.cli promote RUN_ID     # serve that model
docker exec eeg-worker python -m app.cli create-key you@example.com [--days 90]   # keys expire
docker exec -it eeg-worker python -m app.cli set-password you@example.com    # viewer login
```

With the key in `X-API-Key`:

| Request | Does |
|---|---|
| `POST /v1/recordings` (multipart `file`) | Validates it, stores the signal encrypted and queues processing; returns `202 {id}`, or `422` with the reason |
| `DELETE /v1/recordings/{id}` | Deletes the recording and everything derived from it |
| `GET /v1/recordings/{id}` | Status: `queued`, `running`, `completed` or `failed` (with `error`) |
| `GET /v1/recordings/{id}/predictions` | Class probabilities for each 50 s window, every 10 s |
| `GET /v1/recordings` | Your recordings, newest first |
| `GET /v1/me` | Your email, signup date and number of active sessions |
| `GET /v1/recordings/{id}/signal?start_s&end_s&points` | The signal in that range, min/max downsampled to about `points` per channel |
| `POST /v1/webhooks {url, events?}` | Calls `url` on `recording.completed` / `recording.failed`; returns the signing secret once |
| `GET /v1/webhooks`, `DELETE /v1/webhooks/{id}` | List or remove webhooks |

**Uploads** must be one of two formats, up to 100 MB and 4 hours:
- **Parquet** in the Kaggle layout: one numeric column per electrode (`Fp1` … `O2`), 200 Hz, microvolts.
- **EDF / EDF+ (continuous)**: the 19 electrodes, labelled like `Fp1`, `EEG FP1-REF` or `T7` (the 10-10 name for `T3`), at 100 Hz or more, in uV, mV or V. The signal is resampled to 200 Hz.

Every file needs at least 50 s of data, no infinite values, no channel more than 75% missing, and plausible microvolt amplitudes. Only the extracted signal is kept, never the file: filenames and EDF patient fields are discarded. Stored signals are encrypted with AES-256-GCM, and everything is deleted after 30 days.

**Viewer.** https://eeg.tail.sargun.ca/ shows your recordings, the prediction timeline and the raw signal; click the timeline or use ← → to move. You can upload and delete recordings there too. The **Account** page has three tabs:
- **Profile:** your email, change password, log out other sessions, and delete the account with everything in it.
- **API keys:** create a named key that expires in 30–365 days (shown once), see when each was last used, and revoke keys.
- **Webhooks:** add one (its signing secret is shown once), list them, and delete them.

Log in with the password set by `set-password` (12+ characters). The session cookie is HttpOnly, Secure and SameSite=Strict, and lasts 14 days. Writes with the cookie are accepted only when the browser's `Origin` is `PUBLIC_ORIGIN` (default `https://eeg.tail.sargun.ca`; set it in `.env` if the domain changes). Account endpoints (`/v1/keys`, `/v1/me/password`, `/v1/me/sessions`, `/v1/me/delete`) need a viewer login, so a leaked API key can't mint keys or lock you out. To work on the viewer: `cd web && npm install && npm run dev` (proxies `/v1` to `EEG_API_URL`, default the stack above).

**Limits** (HTTP `429` with `Retry-After`): 60 requests a minute per key and 120 per user, 20 uploads an hour, 1 GB of uploads a day, 3 recordings processing at once, 5 webhooks per user, 10 active API keys per user, and 10 login (or password-check) attempts per 15 minutes.

Each webhook carries `X-EEG-Signature: t=<unix time>,v1=<hex HMAC-SHA256(secret, "<t>." + body)>`. Failed deliveries are retried after 1 m, 5 m, 30 m, 2 h and 12 h.

Interactive API docs are at https://eeg.tail.sargun.ca/docs. Logs are JSON lines on stdout, so Promtail ships them to Loki unchanged. Start this stack before Prometheus and NPM, so the networks they join already exist.

`EEG_API_URL=https://eeg.tail.sargun.ca pytest tests/test_e2e.py` runs the end-to-end tests against the stack. They need test mode (`compose.dev.yml`) and a promoted model, and take about a minute because of the rate-limit test.

Alert rules for Grafana live in `~/self-hosting/grafana/provisioning/alerting/eeg.yml`.

## Project layout

| Path | Purpose |
|---|---|
| `eeg/config.py` | Paths and window constants (200 Hz, 50 s windows) |
| `eeg/features.py` | Montage, filtering and band-power features (shared by training and, later, the service) |
| `eeg/dataset.py` | Vote labels, the patient split, and the feature-table builder |
| `eeg/train.py` | LightGBM training, the KL metric, and the one-time test evaluation |
| `app/` | The service: `services/` (all logic, one module per area), `api/` (routes, one file per area), `tasks.py` (Celery), `cli.py` (init, keys, passwords, promote) |
| `web/` | The viewer: React + uPlot, built into the API image |
| `migrations/` | Database schema (Alembic) |
| `compose.yml`, `Dockerfile` | The local service stack |
| `splits.csv` | Fixed patient → train/val/test assignment |
| `tests/` | Tests on synthetic signals |
| `EEG_Research/` | Exploratory notebook with sample data and reference images |

## EEG_Research notebook

To re-execute `EEG_Research.ipynb` and export it to PDF:

```bash
cd EEG_Research
./convert-jupyter.sh
```

This requires `jupyter nbconvert` and a LaTeX install for PDF export.
