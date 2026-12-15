FROM node:24-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web ./
RUN npm run build

FROM python:3.12-slim AS base
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* && useradd --system --home-dir /srv app
WORKDIR /srv
COPY requirements-service.txt .

FROM base AS trainer
RUN pip install --no-cache-dir "tensorflow[and-cuda]~=2.18.0" -r requirements-service.txt
COPY alembic.ini .
COPY migrations migrations
COPY eeg eeg
COPY app app
USER app

FROM base AS app
RUN pip install --no-cache-dir tensorflow-cpu~=2.18.0 -r requirements-service.txt
COPY alembic.ini .
COPY migrations migrations
COPY eeg eeg
COPY app app
COPY --from=web /web/dist web/dist
USER app
