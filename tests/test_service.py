import base64
import hashlib
import hmac
import uuid

import cryptography.exceptions
import httpx
import numpy as np
import pytest

from app import config
from app.services.errors import Rejected
from app.services.keys import ApiKeys
from app.services.processing import RecordingProcessor
from app.services.storage import EncryptedStore, SignalStore
from app.services.webhooks import WebhookOutbox, WebhookSender
from eeg.config import EEG_SAMPLE_RATE


def test_window_starts_cover_recording_at_10s_stride():
    starts = RecordingProcessor.window_starts
    assert starts(120 * EEG_SAMPLE_RATE).tolist() == [0, 10, 20, 30, 40, 50, 60, 70]
    assert starts(50 * EEG_SAMPLE_RATE).tolist() == [0]
    assert starts(49 * EEG_SAMPLE_RATE).tolist() == []


def test_signature_is_hmac_of_timestamp_and_body():
    expected = hmac.new(b"s", b"7.{}", hashlib.sha256).hexdigest()
    assert WebhookSender.sign("s", 7, b"{}") == f"t=7,v1={expected}"


@pytest.mark.parametrize(
    "url", ["file:///etc/passwd", "ftp://example.com/x", "http://127.0.0.1/x", "http://10.0.0.5/x",
            "http://169.254.169.254/latest", "http://[::1]/x", "http:///nohost"],
)  # fmt: skip
def test_webhook_url_rejects_non_http_and_private(url):
    with pytest.raises(Rejected):
        WebhookSender.check_url(url)


def test_webhook_url_accepts_public_address():
    WebhookSender.check_url("https://1.1.1.1/hook")


def test_send_connects_to_the_checked_ip(monkeypatch):
    sent = {}
    monkeypatch.setattr(
        WebhookSender, "check_url", staticmethod(lambda url: "2606:4700::1")
    )
    monkeypatch.setattr(
        httpx.Client,
        "post",
        lambda self, url, **kw: sent.update(url=url, **kw) or httpx.Response(204),
    )
    with httpx.Client() as client:
        assert (
            WebhookSender().send(
                client, "https://hooks.example.com:8443/x?y=1", "s", {}
            )
            is None
        )
    assert sent["url"] == "https://[2606:4700::1]:8443/x?y=1"
    assert sent["headers"]["Host"] == "hooks.example.com:8443"
    assert sent["extensions"] == {"sni_hostname": "hooks.example.com"}


def test_failed_deliveries_back_off_then_give_up():
    outbox = WebhookOutbox(db=None)
    assert outbox.outcome(None, 1) == ("delivered", 0)
    assert outbox.outcome("HTTP 500", 1) == ("pending", 60)
    assert outbox.outcome("HTTP 500", 5) == ("pending", 43200)
    assert outbox.outcome("HTTP 500", 6) == ("failed", 0)


def test_stored_recordings_are_encrypted_and_bound_to_their_id(monkeypatch):
    monkeypatch.setattr(config, "DATA_KEY", base64.b64encode(bytes(32)).decode())
    store = EncryptedStore("test")
    a, b = uuid.uuid4(), uuid.uuid4()
    blob = store.encrypt(a, b"eeg samples")
    assert b"eeg samples" not in blob and store.decrypt(a, blob) == b"eeg samples"
    for bad_id, bad_blob in [(b, blob), (a, blob[:-1] + bytes([blob[-1] ^ 1]))]:
        with pytest.raises(cryptography.exceptions.InvalidTag):
            store.decrypt(bad_id, bad_blob)


def test_api_key_digest_needs_the_pepper(monkeypatch):
    monkeypatch.setattr(config, "API_KEY_PEPPER", "")
    with pytest.raises(RuntimeError):
        ApiKeys.digest("secret")
    monkeypatch.setattr(config, "API_KEY_PEPPER", "p1")
    first = ApiKeys.digest("secret")
    monkeypatch.setattr(config, "API_KEY_PEPPER", "p2")
    assert ApiKeys.digest("secret") != first


def test_downsampling_keeps_peaks_and_clips_the_range():
    signal = np.zeros((19, 60 * EEG_SAMPLE_RATE), dtype="float32")
    signal[3, 10 * EEG_SAMPLE_RATE + 7] = 500
    signal[5, :] = np.nan
    view = SignalStore.downsample(signal, 5, 100, points=200)
    data = np.array(view["data"], dtype=float)
    assert view["start_s"] == 5 and data.shape == (19, 200)
    assert data[3].max() == 500
    assert np.isnan(data[5]).all() and view["data"][5][0] is None
    assert view["step_s"] * data.shape[1] == pytest.approx(55, rel=0.01)

    raw = SignalStore.downsample(signal, 0, 1, points=2000)
    assert (
        len(raw["data"][0]) == EEG_SAMPLE_RATE and raw["step_s"] == 1 / EEG_SAMPLE_RATE
    )


def test_api_and_tasks_import():
    import app.api
    import app.tasks

    assert app.api.app.routes and app.tasks.celery.tasks
