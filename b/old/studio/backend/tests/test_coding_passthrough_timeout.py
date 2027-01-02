"""The Coding passthrough opens its stream with the provider's own read bounds."""

import httpx

from core.inference import external_provider as ep


def test_open_chat_completions_uses_stream_bounds(monkeypatch):
    seen = {}

    def fake_post(client, url, body, *, headers, timeout):
        seen["url"] = url
        seen["timeout"] = timeout
        return "stream"

    monkeypatch.setattr(ep, "_stream_post_with_compat_fallbacks", fake_post)
    client = ep.ExternalProviderClient(
        "custom", "http://127.0.0.1:9/v1", "", managed_loopback = True, first_token_timeout_minutes = 3
    )

    assert client.open_chat_completions({"model": "m", "messages": []}) == "stream"
    assert seen["url"].endswith("/chat/completions")
    assert isinstance(seen["timeout"], httpx.Timeout)
    assert seen["timeout"].read >= 180
