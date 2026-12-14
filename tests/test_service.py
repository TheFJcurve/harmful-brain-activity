import hashlib
import hmac

import httpx
import numpy as np
import pytest

from app import config
from app.services import keys, processing, storage, webhooks
from eeg.config import EEG_SAMPLE_RATE


def test_window_starts_cover_recording_at_10s_stride():
    assert processing.window_starts(120 * EEG_SAMPLE_RATE).tolist() == [
        0,
        10,
        20,
        30,
        40,
        50,
        60,
        70,
    ]
    assert processing.window_starts(50 * EEG_SAMPLE_RATE).tolist() == [0]
    assert processing.window_starts(49 * EEG_SAMPLE_RATE).tolist() == []


def test_signature_is_hmac_of_timestamp_and_body():
    expected = hmac.new(b"s", b"7.{}", hashlib.sha256).hexdigest()
    assert webhooks.sign("s", 7, b"{}") == f"t=7,v1={expected}"


@pytest.mark.parametrize(
    "url", ["file:///etc/passwd", "ftp://example.com/x", "http://127.0.0.1/x", "http://10.0.0.5/x",
            "http://169.254.169.254/latest", "http://[::1]/x", "http:///nohost"],
)  # fmt: skip
def test_webhook_url_rejects_non_http_and_private(url):
    with pytest.raises(ValueError):
        webhooks.check_webhook_url(url)


def test_webhook_url_accepts_public_address():
    webhooks.check_webhook_url("https://1.1.1.1/hook")


def test_send_connects_to_the_checked_ip(monkeypatch):
    sent = {}
    monkeypatch.setattr(webhooks, "check_webhook_url", lambda url: "2606:4700::1")
    monkeypatch.setattr(
        httpx.Client,
        "post",
        lambda self, url, **kw: sent.update(url=url, **kw) or httpx.Response(204),
    )
    assert webhooks._send("https://hooks.example.com:8443/x?y=1", "s", {}) is None
    assert sent["url"] == "https://[2606:4700::1]:8443/x?y=1"
    assert sent["headers"]["Host"] == "hooks.example.com:8443"
    assert sent["extensions"] == {"sni_hostname": "hooks.example.com"}


def test_stored_recordings_are_encrypted_and_bound_to_their_id(monkeypatch):
    import base64
    import uuid

    import cryptography.exceptions

    monkeypatch.setattr(config, "DATA_KEY", base64.b64encode(bytes(32)).decode())
    a, b = uuid.uuid4(), uuid.uuid4()
    blob = storage.encrypt(a, b"eeg samples")
    assert b"eeg samples" not in blob and storage.decrypt(a, blob) == b"eeg samples"
    for bad_id, bad_blob in [(b, blob), (a, blob[:-1] + bytes([blob[-1] ^ 1]))]:
        with pytest.raises(cryptography.exceptions.InvalidTag):
            storage.decrypt(bad_id, bad_blob)


def test_api_key_digest_needs_the_pepper(monkeypatch):
    monkeypatch.setattr(config, "API_KEY_PEPPER", "")
    with pytest.raises(RuntimeError):
        keys._key_digest("secret")
    monkeypatch.setattr(config, "API_KEY_PEPPER", "p1")
    first = keys._key_digest("secret")
    monkeypatch.setattr(config, "API_KEY_PEPPER", "p2")
    assert keys._key_digest("secret") != first


def test_signal_view_keeps_peaks_and_clips_the_range():
    from app.services.recordings import signal_view

    signal = np.zeros((19, 60 * EEG_SAMPLE_RATE), dtype="float32")
    signal[3, 10 * EEG_SAMPLE_RATE + 7] = 500  # one-sample spike
    signal[5, :] = np.nan
    view = signal_view(signal, 5, 100, points=200)
    data = np.array(view["data"], dtype=float)
    assert view["start_s"] == 5 and data.shape == (19, 200)
    assert data[3].max() == 500  # min/max buckets keep the spike
    assert np.isnan(data[5]).all() and view["data"][5][0] is None
    assert view["step_s"] * data.shape[1] == pytest.approx(55, rel=0.01)

    raw = signal_view(signal, 0, 1, points=2000)  # fewer samples than points: no downsampling
    assert len(raw["data"][0]) == EEG_SAMPLE_RATE and raw["step_s"] == 1 / EEG_SAMPLE_RATE
