FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* && useradd --system --home-dir /srv app
WORKDIR /srv
COPY requirements-service.txt .
RUN pip install --no-cache-dir -r requirements-service.txt
COPY alembic.ini .
COPY migrations migrations
COPY eeg eeg
COPY app app
USER app
