"""End to end against the running stack, started with compose.dev.yml and a promoted model:
EEG_API_URL=https://eeg.tail.sargun.ca pytest tests/test_e2e.py"""

import io
import json
import os
import queue
import subprocess
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx
import numpy as np
import pytest
from test_features import recording
from test_ingest import EDF_LABELS, edf, sine

from app.services import webhooks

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


def new_key(days: int = 1) -> str:
    command = ["docker", "exec", "eeg-worker", "python", "-m", "app.cli", "create-key",
               f"e2e-{uuid.uuid4()}@example.test", "--days", str(days)]  # fmt: skip
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


def upload(key: str, content: bytes, expect: int = 202) -> dict:
    r = httpx.post(f"{API}/v1/recordings", headers={"X-API-Key": key}, files={"file": ("r", content)}, timeout=60)
    assert r.status_code == expect, r.text
    return r.json()


def wait_for_hook(received, secret: str, recording_id: str) -> dict:
    while True:
        signature, body = received.get(timeout=120)
        payload = json.loads(body)
        if payload["recording_id"] == recording_id:
            timestamp = int(signature.split(",")[0].removeprefix("t="))
            assert signature == webhooks.sign(secret, timestamp, body)
            return payload


def test_upload_to_signed_webhook_and_predictions(hooks):
    port, received = hooks
    key = new_key()
    headers = {"X-API-Key": key}
    hook = httpx.post(f"{API}/v1/webhooks", headers=headers, json={"url": f"http://host.docker.internal:{port}/hook"})
    assert hook.status_code == 201, hook.text
    secret = hook.json()["secret"]

    rng = np.random.default_rng(0)
    buffer = io.BytesIO()
    recording(120, lambda i, e, t: rng.normal(scale=30, size=t.size)).astype("float32").to_parquet(buffer)
    good = upload(key, buffer.getvalue())["id"]
    assert wait_for_hook(received, secret, good)["status"] == "completed"
    predictions = httpx.get(f"{API}/v1/recordings/{good}/predictions", headers=headers).json()
    assert [w["window_start_s"] for w in predictions["windows"]] == list(range(0, 80, 10))
    assert all(abs(sum(v for k, v in w.items() if k != "window_start_s") - 1) < 1e-3 for w in predictions["windows"])

    from_edf = upload(key, edf(sine(256), EDF_LABELS, 256))["id"]
    assert wait_for_hook(received, secret, from_edf)["status"] == "completed"
    assert httpx.get(f"{API}/v1/recordings/{from_edf}", headers=headers).json()["duration_s"] == 60

    assert "Parquet" in upload(key, b"PAR1 but not really parquet", expect=422)["detail"]
    assert "Kaggle layout or an EDF" in upload(key, b"a,b\n1,2\n", expect=422)["detail"]

    assert httpx.get(f"{API}/v1/recordings/{good}", headers={"X-API-Key": "eeg_nope_nope"}).status_code == 401
    assert httpx.get(f"{API}/v1/recordings/{good}", headers={"X-API-Key": new_key()}).status_code == 404

    assert httpx.delete(f"{API}/v1/recordings/{good}", headers=headers).status_code == 204
    assert httpx.get(f"{API}/v1/recordings/{good}", headers=headers).status_code == 404


def test_expired_keys_are_refused():
    assert httpx.get(f"{API}/v1/webhooks", headers={"X-API-Key": new_key(days=0)}).status_code == 401


def test_webhooks_are_capped_per_user():
    headers = {"X-API-Key": new_key()}
    codes = [httpx.post(f"{API}/v1/webhooks", headers=headers, json={"url": "https://example.com/hook"}).status_code
             for _ in range(6)]  # fmt: skip
    assert codes == [201] * 5 + [422]


def test_requests_are_rate_limited_per_key():
    headers = {"X-API-Key": new_key()}
    time.sleep(60 - time.time() % 60 + 0.5)  # start of a fresh window, so all 61 land in it
    with httpx.Client() as client:
        responses = [client.get(f"{API}/v1/webhooks", headers=headers) for _ in range(61)]
    assert [r.status_code for r in responses] == [200] * 60 + [429]
    assert 0 < int(responses[-1].headers["Retry-After"]) <= 60
