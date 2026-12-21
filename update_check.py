"""Vérification de la dernière release GitHub de Baub LLM."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse

import httpx

RELEASES_LATEST_API = "https://api.github.com/repos/baubai7003/baub-llm/releases/latest"
RELEASES_PAGE = "https://github.com/baubai7003/baub-llm/releases/latest"
_GITHUB_HOSTS = {"github.com", "www.github.com"}


def _parse_version(raw: str) -> tuple[int, ...] | None:
    match = re.match(r"^\s*v?(\d+(?:\.\d+)*)", str(raw or ""))
    if not match:
        return None
    return tuple(int(part) for part in match.group(1).split("."))


def is_newer_version(latest: str, current: str) -> bool:
    latest_parts = _parse_version(latest)
    current_parts = _parse_version(current)
    if latest_parts is None or current_parts is None:
        return False
    length = max(len(latest_parts), len(current_parts))
    padded_latest = latest_parts + (0,) * (length - len(latest_parts))
    padded_current = current_parts + (0,) * (length - len(current_parts))
    return padded_latest > padded_current


def _github_https_url(value: Any, fallback: str) -> str:
    url = str(value or "").strip()
    try:
        parsed = urlparse(url)
    except ValueError:
        return fallback
    if parsed.scheme == "https" and (parsed.hostname or "").lower() in _GITHUB_HOSTS:
        return url
    return fallback


def _pick_installer_url(assets: Any, fallback: str) -> str:
    for asset in assets if isinstance(assets, list) else []:
        if not isinstance(asset, dict):
            continue
        name = str(asset.get("name") or "").lower()
        if name.startswith("baubllm-setup-") and name.endswith(".exe"):
            url = _github_https_url(asset.get("browser_download_url"), "")
            if url:
                return url
    return fallback


async def check_latest_release(current_version: str) -> dict[str, Any]:
    """Interroge l'API GitHub : renvoie la dernière version publiée et le lien de téléchargement."""
    result: dict[str, Any] = {
        "current_version": current_version,
        "latest_version": "",
        "update_available": False,
        "download_url": RELEASES_PAGE,
        "release_url": RELEASES_PAGE,
        "error": "",
    }
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "BaubLLM"}
    try:
        async with httpx.AsyncClient(timeout=6.0, follow_redirects=True, headers=headers) as client:
            resp = await client.get(RELEASES_LATEST_API)
    except httpx.HTTPError:
        result["error"] = "Impossible de joindre GitHub."
        return result
    if resp.status_code == 404:
        result["error"] = "Aucune release publiée."
        return result
    if resp.status_code >= 400:
        result["error"] = f"GitHub a répondu HTTP {resp.status_code}."
        return result
    try:
        data = resp.json()
    except ValueError:
        result["error"] = "Réponse GitHub illisible."
        return result
    if not isinstance(data, dict):
        result["error"] = "Réponse GitHub illisible."
        return result
    latest = str(data.get("tag_name") or "").strip().lstrip("vV")
    if _parse_version(latest) is None:
        result["error"] = "Version de release illisible."
        return result
    result["latest_version"] = latest
    result["release_url"] = _github_https_url(data.get("html_url"), RELEASES_PAGE)
    result["download_url"] = _pick_installer_url(data.get("assets"), result["release_url"])
    result["update_available"] = is_newer_version(latest, current_version)
    return result
