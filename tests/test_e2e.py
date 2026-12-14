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

from app.services.webhooks import WebhookSender

API = os.environ.get("EEG_API_URL")
pytestmark = pytest.mark.skipif(not API, reason="set EEG_API_URL to run against the Compose stack")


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


def cli(*args: str, stdin: str | None = None) -> str:
    command = ["docker", "exec", "-i", "eeg-worker", "python", "-m", "app.cli", *args]
    return subprocess.run(command, input=stdin, check=True, capture_output=True, text=True).stdout.strip()


def new_key(days: int = 1, email: str | None = None) -> str:
    return cli("create-key", email or f"e2e-{uuid.uuid4()}@example.test", "--days", str(days))


def upload(key: str, content: bytes, expect: int = 202) -> dict:
    r = httpx.post(
        f"{API}/v1/recordings",
        headers={"X-API-Key": key},
        files={"file": ("r", content)},
        timeout=60,
    )
    assert r.status_code == expect, r.text
    return r.json()


def wait_for_hook(received, secret: str, recording_id: str) -> dict:
    while True:
        signature, body = received.get(timeout=120)
        payload = json.loads(body)
        if payload["recording_id"] == recording_id:
            timestamp = int(signature.split(",")[0].removeprefix("t="))
            assert signature == WebhookSender.sign(secret, timestamp, body)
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
    recording(120, lambda i, e, t: rng.normal(scale=30, size=t.size)).astype("float32").to_parquet(buffer)
    good = upload(key, buffer.getvalue())["id"]
    assert wait_for_hook(received, secret, good)["status"] == "completed"
    predictions = httpx.get(f"{API}/v1/recordings/{good}/predictions", headers=headers).json()
    assert [w["window_start_s"] for w in predictions["windows"]] == list(range(0, 80, 10))
    assert all(abs(sum(v for k, v in w.items() if k != "window_start_s") - 1) < 1e-3 for w in predictions["windows"])
    scored = httpx.get(f"{API}/v1/recordings/{good}", headers=headers).json()
    highest_window_probability = max(v for w in predictions["windows"] for k, v in w.items() if k != "window_start_s")
    assert scored["top_class"] in predictions["windows"][0]
    assert abs(scored["top_confidence"] - highest_window_probability) < 1e-5

    from_edf = upload(key, edf(sine(256), EDF_LABELS, 256))["id"]
    assert wait_for_hook(received, secret, from_edf)["status"] == "completed"
    assert httpx.get(f"{API}/v1/recordings/{from_edf}", headers=headers).json()["duration_s"] == 60

    assert "Parquet" in upload(key, b"PAR1 but not really parquet", expect=422)["detail"]
    assert "Kaggle layout or an EDF" in upload(key, b"a,b\n1,2\n", expect=422)["detail"]

    assert httpx.get(f"{API}/v1/recordings/{good}", headers={"X-API-Key": "eeg_nope_nope"}).status_code == 401
    assert httpx.get(f"{API}/v1/recordings/{good}", headers={"X-API-Key": new_key()}).status_code == 404

    assert httpx.delete(f"{API}/v1/recordings/{good}", headers=headers).status_code == 204
    assert httpx.get(f"{API}/v1/recordings/{good}", headers=headers).status_code == 404


def test_viewer_login_reads_only():
    email, password = f"e2e-{uuid.uuid4()}@example.test", "correct horse battery"
    key = new_key(email=email)
    cli("set-password", email, stdin=password + "\n")
    buffer = io.BytesIO()
    recording(60, lambda i, e, t: 40 * np.sin(2 * np.pi * 10 * t)).astype("float32").to_parquet(buffer)
    recording_id = upload(key, buffer.getvalue())["id"]

    page = httpx.get(f"{API}/")
    assert page.status_code == 200 and '<div id="root">' in page.text
    assert "default-src 'self'" in page.headers["Content-Security-Policy"]

    with httpx.Client(base_url=API) as browser:
        assert (
            browser.post(
                "/v1/session",
                headers={"Origin": API},
                json={"email": email, "password": "wrong password!"},
            ).status_code
            == 401
        )
        login = browser.post(
            "/v1/session",
            headers={"Origin": API},
            json={"email": email.upper(), "password": password},
        )
        assert login.status_code == 204, login.text
        cookie = login.headers["set-cookie"]
        assert cookie.startswith("__Host-eeg_session=") and "HttpOnly" in cookie and "SameSite=strict" in cookie
        assert browser.post("/v1/session", json={"email": email, "password": password}).status_code == 403

        assert recording_id in [r["id"] for r in browser.get("/v1/recordings").json()]
        signal = browser.get(
            f"/v1/recordings/{recording_id}/signal",
            params={"start_s": 50, "end_s": 70, "points": 100},
        ).json()
        assert signal["start_s"] == 50 and len(signal["channels"]) == 19 and len(signal["data"][0]) == 100
        assert max(signal["data"][0]) == pytest.approx(40, abs=1)

        assert browser.delete(f"/v1/recordings/{recording_id}").status_code == 403
        assert browser.post("/v1/recordings", files={"file": ("r", buffer.getvalue())}).status_code == 403

        assert browser.delete("/v1/session", headers={"Origin": API}).status_code == 204
        assert browser.get("/v1/recordings").status_code == 401

    other = httpx.get(f"{API}/v1/recordings/{recording_id}/signal", headers={"X-API-Key": new_key()})
    assert other.status_code == 404


def test_account_writes_need_the_viewer_origin():
    email, password = f"e2e-{uuid.uuid4()}@example.test", "correct horse battery"
    first_key = new_key(email=email)
    cli("set-password", email, stdin=password + "\n")
    ours, sibling = {"Origin": API}, {"Origin": "https://grafana.tail.sargun.ca"}

    with httpx.Client(base_url=API) as browser:
        assert (
            browser.post(
                "/v1/session",
                headers={"Origin": API},
                json={"email": email, "password": password},
            ).status_code
            == 204
        )
        assert browser.get("/v1/me").json()["email"] == email

        assert browser.post("/v1/keys", json={"name": "x"}).status_code == 403
        assert browser.post("/v1/keys", json={"name": "x"}, headers=sibling).status_code == 403
        created = browser.post("/v1/keys", json={"name": "lab", "days": 30}, headers=ours)
        assert created.status_code == 201, created.text
        key = created.json()["key"]
        assert httpx.get(f"{API}/v1/recordings", headers={"X-API-Key": key}).status_code == 200
        listed = {k["prefix"]: k for k in browser.get("/v1/keys").json()}
        assert listed[key.split("_")[1]]["name"] == "lab" and listed[key.split("_")[1]]["last_used_at"]

        assert httpx.post(f"{API}/v1/keys", headers={"X-API-Key": key}, json={}).status_code == 403
        assert browser.delete(f"/v1/keys/{key.split('_')[1]}", headers=ours).status_code == 204
        assert httpx.get(f"{API}/v1/recordings", headers={"X-API-Key": key}).status_code == 401

        wrong = {
            "current_password": "not it at all",
            "new_password": "another long password",
        }
        assert browser.put("/v1/me/password", json=wrong, headers=ours).status_code == 403
        change = {"current_password": password, "new_password": "another long password"}
        assert browser.put("/v1/me/password", json=change, headers=ours).status_code == 204
        assert browser.get("/v1/me").status_code == 200

        assert (
            browser.post(
                "/v1/me/delete",
                json={"password": "another long password"},
                headers=ours,
            ).status_code
            == 204
        )
        assert browser.get("/v1/me").status_code == 401
    assert httpx.get(f"{API}/v1/recordings", headers={"X-API-Key": first_key}).status_code == 401


def test_expired_keys_are_refused():
    assert httpx.get(f"{API}/v1/webhooks", headers={"X-API-Key": new_key(days=0)}).status_code == 401


def test_webhooks_are_capped_per_user():
    headers = {"X-API-Key": new_key()}
    codes = [
        httpx.post(f"{API}/v1/webhooks", headers=headers, json={"url": "https://example.com/hook"}).status_code
        for _ in range(6)
    ]
    assert codes == [201] * 5 + [422]


def test_requests_are_rate_limited_per_key():
    headers = {"X-API-Key": new_key()}
    wait_for_next_minute = 60 - time.time() % 60 + 0.5
    time.sleep(wait_for_next_minute)
    with httpx.Client() as client:
        responses = [client.get(f"{API}/v1/webhooks", headers=headers) for _ in range(61)]
    assert [r.status_code for r in responses] == [200] * 60 + [429]
    assert 0 < int(responses[-1].headers["Retry-After"]) <= 60
