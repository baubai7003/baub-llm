import asyncio

import httpx
import pytest

import update_check


def _patch_httpx(monkeypatch, handler):
    real_client = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(update_check.httpx, "AsyncClient", factory)


def _release_json(**overrides):
    data = {
        "tag_name": "v1.7.0",
        "html_url": "https://github.com/baubai7003/baub-llm/releases/tag/v1.7.0",
        "assets": [
            {
                "name": "README.md",
                "browser_download_url": "https://github.com/baubai7003/baub-llm/releases/download/v1.7.0/README.md",
            },
            {
                "name": "BaubLLM-Setup-1.7.0.exe",
                "browser_download_url": "https://github.com/baubai7003/baub-llm/releases/download/v1.7.0/BaubLLM-Setup-1.7.0.exe",
            },
        ],
    }
    data.update(overrides)
    return data


def test_is_newer_version_compares_numbers():
    assert update_check.is_newer_version("1.7.0", "1.6.0")
    assert update_check.is_newer_version("v1.10.0", "1.9.9")
    assert update_check.is_newer_version("1.6.1", "1.6")
    assert not update_check.is_newer_version("1.6.0", "1.6.0")
    assert not update_check.is_newer_version("1.6", "1.6.0")
    assert not update_check.is_newer_version("1.5.9", "1.6.0")
    assert not update_check.is_newer_version("", "1.6.0")
    assert not update_check.is_newer_version("abc", "1.6.0")


def test_check_latest_release_reports_new_version(monkeypatch):
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["accept"] = request.headers.get("accept", "")
        return httpx.Response(200, json=_release_json())

    _patch_httpx(monkeypatch, handler)
    result = asyncio.run(update_check.check_latest_release("1.6.0"))
    assert seen["url"] == update_check.RELEASES_LATEST_API
    assert "github" in seen["accept"]
    assert result["current_version"] == "1.6.0"
    assert result["latest_version"] == "1.7.0"
    assert result["update_available"] is True
    assert result["download_url"].endswith("/BaubLLM-Setup-1.7.0.exe")
    assert result["release_url"] == "https://github.com/baubai7003/baub-llm/releases/tag/v1.7.0"
    assert result["error"] == ""


def test_check_latest_release_same_version_without_installer(monkeypatch):
    payload = _release_json(tag_name="1.6.0", assets=[])
    _patch_httpx(monkeypatch, lambda request: httpx.Response(200, json=payload))
    result = asyncio.run(update_check.check_latest_release("1.6.0"))
    assert result["latest_version"] == "1.6.0"
    assert result["update_available"] is False
    assert result["download_url"] == result["release_url"]


def test_check_latest_release_ignores_untrusted_urls(monkeypatch):
    payload = _release_json(
        html_url="javascript:alert(1)",
        assets=[
            {
                "name": "BaubLLM-Setup-1.7.0.exe",
                "browser_download_url": "https://evil.example/BaubLLM-Setup-1.7.0.exe",
            },
            {
                "name": "BaubLLM-Setup-1.7.0.exe",
                "browser_download_url": "http://github.com/BaubLLM-Setup-1.7.0.exe",
            },
        ],
    )
    _patch_httpx(monkeypatch, lambda request: httpx.Response(200, json=payload))
    result = asyncio.run(update_check.check_latest_release("1.6.0"))
    assert result["update_available"] is True
    assert result["download_url"] == update_check.RELEASES_PAGE
    assert result["release_url"] == update_check.RELEASES_PAGE


@pytest.mark.parametrize(
    ("response", "expected_error"),
    [
        (httpx.Response(404, json={"message": "Not Found"}), "Aucune release publiée."),
        (httpx.Response(403, json={"message": "rate limit"}), "GitHub a répondu HTTP 403."),
        (httpx.Response(200, content=b"pas du json"), "Réponse GitHub illisible."),
        (httpx.Response(200, json=["liste"]), "Réponse GitHub illisible."),
        (httpx.Response(200, json=_release_json(tag_name="version-inconnue")), "Version de release illisible."),
    ],
)
def test_check_latest_release_handles_bad_responses(monkeypatch, response, expected_error):
    _patch_httpx(monkeypatch, lambda request: response)
    result = asyncio.run(update_check.check_latest_release("1.6.0"))
    assert result["error"] == expected_error
    assert result["update_available"] is False
    assert result["download_url"] == update_check.RELEASES_PAGE


def test_check_latest_release_handles_network_error(monkeypatch):
    def handler(request):
        raise httpx.ConnectError("réseau indisponible", request=request)

    _patch_httpx(monkeypatch, handler)
    result = asyncio.run(update_check.check_latest_release("1.6.0"))
    assert result["error"] == "Impossible de joindre GitHub."
    assert result["update_available"] is False
