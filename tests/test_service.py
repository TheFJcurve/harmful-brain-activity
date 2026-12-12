import hashlib
import hmac

import httpx
import pytest

from app import services
from eeg.config import EEG_SAMPLE_RATE


def test_window_starts_cover_recording_at_10s_stride():
    assert services.window_starts(120 * EEG_SAMPLE_RATE).tolist() == [
        0,
        10,
        20,
        30,
        40,
        50,
        60,
        70,
    ]
    assert services.window_starts(50 * EEG_SAMPLE_RATE).tolist() == [0]
    assert services.window_starts(49 * EEG_SAMPLE_RATE).tolist() == []


def test_signature_is_hmac_of_timestamp_and_body():
    expected = hmac.new(b"s", b"7.{}", hashlib.sha256).hexdigest()
    assert services.sign("s", 7, b"{}") == f"t=7,v1={expected}"


@pytest.mark.parametrize(
    "url", ["file:///etc/passwd", "ftp://example.com/x", "http://127.0.0.1/x", "http://10.0.0.5/x",
            "http://169.254.169.254/latest", "http://[::1]/x", "http:///nohost"],
)  # fmt: skip
def test_webhook_url_rejects_non_http_and_private(url):
    with pytest.raises(ValueError):
        services.check_webhook_url(url)


def test_webhook_url_accepts_public_address():
    services.check_webhook_url("https://1.1.1.1/hook")


def test_send_connects_to_the_checked_ip(monkeypatch):
    sent = {}
    monkeypatch.setattr(services, "check_webhook_url", lambda url: "2606:4700::1")
    monkeypatch.setattr(
        httpx.Client,
        "post",
        lambda self, url, **kw: sent.update(url=url, **kw) or httpx.Response(204),
    )
    assert services._send("https://hooks.example.com:8443/x?y=1", "s", {}) is None
    assert sent["url"] == "https://[2606:4700::1]:8443/x?y=1"
    assert sent["headers"]["Host"] == "hooks.example.com:8443"
    assert sent["extensions"] == {"sni_hostname": "hooks.example.com"}
