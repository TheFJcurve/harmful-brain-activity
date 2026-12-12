"""End to end against the running Compose stack (started with WEBHOOK_ALLOW_PRIVATE=1 and a promoted model):
EEG_API_URL=http://localhost:8000 pytest tests/test_e2e.py"""

import io
import json
import os
import queue
import threading
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx
import numpy as np
import pytest
from test_features import recording

from app import services
from app.db import connection

API = os.environ.get("EEG_API_URL")
pytestmark = pytest.mark.skipif(
    not API, reason="set EEG_API_URL to run against the Compose stack"
)


@pytest.fixture(scope="module")
def hooks():
    received = queue.Queue()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            received.put((self.headers["X-EEG-Signature"], body))
            self.send_response(204)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("0.0.0.0", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1], received
    server.shutdown()


def new_key() -> str:
    with connection() as db:
        return services.create_api_key(db, f"e2e-{uuid.uuid4()}@example.test")


def upload(key: str, content: bytes) -> str:
    r = httpx.post(
        f"{API}/v1/recordings",
        headers={"X-API-Key": key},
        files={"file": ("r.parquet", content)},
    )
    assert r.status_code == 202, r.text
    return r.json()["id"]


def wait_for_hook(received, secret: str, recording_id: str) -> dict:
    while True:
        signature, body = received.get(timeout=120)
        payload = json.loads(body)
        if payload["recording_id"] == recording_id:
            timestamp = int(signature.split(",")[0].removeprefix("t="))
            assert signature == services.sign(secret, timestamp, body)
            return payload


def test_upload_to_signed_webhook_and_predictions(hooks):
    port, received = hooks
    key = new_key()
    headers = {"X-API-Key": key}
    hook = httpx.post(
        f"{API}/v1/webhooks",
        headers=headers,
        json={"url": f"http://host.docker.internal:{port}/hook"},
    )
    assert hook.status_code == 201, hook.text
    secret = hook.json()["secret"]

    rng = np.random.default_rng(0)
    buffer = io.BytesIO()
    recording(120, lambda i, e, t: rng.normal(scale=30, size=t.size)).astype(
        "float32"
    ).to_parquet(buffer)
    good = upload(key, buffer.getvalue())
    assert wait_for_hook(received, secret, good)["status"] == "completed"
    predictions = httpx.get(
        f"{API}/v1/recordings/{good}/predictions", headers=headers
    ).json()
    assert [w["window_start_s"] for w in predictions["windows"]] == list(
        range(0, 80, 10)
    )
    assert all(
        abs(sum(v for k, v in w.items() if k != "window_start_s") - 1) < 1e-3
        for w in predictions["windows"]
    )

    bad = upload(key, b"PAR1 but not really parquet")
    failed = wait_for_hook(received, secret, bad)
    assert failed["status"] == "failed" and "parquet" in failed["error"]

    assert (
        httpx.get(
            f"{API}/v1/recordings/{good}", headers={"X-API-Key": "eeg_nope_nope"}
        ).status_code
        == 401
    )
    assert (
        httpx.get(
            f"{API}/v1/recordings/{good}", headers={"X-API-Key": new_key()}
        ).status_code
        == 404
    )
    assert (
        httpx.post(
            f"{API}/v1/recordings", headers=headers, files={"file": ("x.csv", b"a,b\n")}
        ).status_code
        == 415
    )
