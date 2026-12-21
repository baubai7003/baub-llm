"""Simple web page reader plugin with SSRF protection and clean HTML extraction."""

from __future__ import annotations

import html
import ipaddress
import re
import socket
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urlparse

import httpx

PLUGIN_INFO = {
    "id": "web_fetch",
    "name": "Lecture Web",
    "description": "Récupère le texte brut d'une page web à partir d'une URL publique.",
    "version": "1.1.0",
}

MAX_CHARS = 4000


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in ("script", "style", "noscript", "svg"):
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in ("script", "style", "noscript", "svg") and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._parts.append(data)

    def get_text(self) -> str:
        raw = html.unescape(" ".join(self._parts))
        return re.sub(r"\s+", " ", raw).strip()


def _is_forbidden_host(hostname: str) -> bool:
    if not hostname:
        return True
    lower = hostname.lower().strip(".")
    if lower in ("localhost", "localhost.localdomain") or lower.endswith(".local"):
        return True

    try:
        infos = socket.getaddrinfo(hostname, None)
    except OSError:
        return False

    for info in infos:
        ip_str = info[4][0].split("%")[0]
        try:
            ip = ipaddress.ip_address(ip_str)
        except ValueError:
            continue
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved:
            return True
    return False


def fetch_url(arguments: dict[str, Any]) -> str:
    url = str(arguments.get("url", "")).strip()
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return "Erreur : l'URL doit commencer par http:// ou https://"

    if _is_forbidden_host(parsed.hostname or ""):
        return "Erreur : accès refusé aux adresses locales ou privées (protection SSRF)."

    try:
        with httpx.Client(timeout=15.0, follow_redirects=True) as client:
            resp = client.get(url, headers={"User-Agent": "BaubLLM/1.1"})
        resp.raise_for_status()

        # Check final URL after redirects too
        final_host = urlparse(str(resp.url)).hostname or ""
        if _is_forbidden_host(final_host):
            return "Erreur : redirection vers une adresse locale ou privée bloquée."

        parser = _TextExtractor()
        parser.feed(resp.text)
        parser.close()
        text = parser.get_text()
        if not text:
            return "La page ne contient pas de texte lisible."
        return text[:MAX_CHARS]
    except Exception as exc:
        return f"Impossible de lire l'URL {url} : {exc}"


TOOLS = [
    {
        "name": "fetch_url",
        "dangerous": True,
        "description": "Télécharge et extrait le texte d'une page web depuis son URL.",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "URL complète (https://...)"}
            },
            "required": ["url"],
        },
        "handler": fetch_url,
    }
]
