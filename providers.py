"""Model providers for local LLMs (Ollama, GGUF) and remote OpenAI-compatible servers."""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import json
import re
import threading
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlunparse

import httpx

import model_compat
import storage
from usage import record_usage


class ProviderError(Exception):
    """Raised when a model provider fails to respond."""


class NativeToolsUnsupported(ProviderError):
    """The model/server does not support native tool calling (the agent falls back to text mode)."""


class _StreamOptionsRejected(ProviderError):
    """Server refused the `stream_options` field (older OpenAI-compatible servers)."""


DEFAULT_GGUF_CONTEXT = 4096
DEFAULT_GGUF_GPU_LAYERS = -1


_HTTP_CLIENT: httpx.AsyncClient | None = None
_GGUF_CACHE: dict[str, tuple[Any, threading.Lock]] = {}
_GGUF_LOAD_LOCK = threading.Lock()
_GGUF_LOADED_PATHS: set[str] = set()
_GGUF_STATE_LOCK = threading.Lock()
_OLLAMA_CONTEXT_TTL = 600.0
_OLLAMA_CONTEXT_FAIL_TTL = 30.0
_ollama_context_cache: dict[str, tuple[float, int | None]] = {}


def _get_http_client() -> httpx.AsyncClient:
    """Return a shared AsyncClient for connection pooling."""
    global _HTTP_CLIENT
    if _HTTP_CLIENT is None or _HTTP_CLIENT.is_closed:
        _HTTP_CLIENT = httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0))
    return _HTTP_CLIENT


async def close_http_client() -> None:
    """Close the shared AsyncClient on application shutdown."""
    global _HTTP_CLIENT
    if _HTTP_CLIENT is not None and not _HTTP_CLIENT.is_closed:
        await _HTTP_CLIENT.aclose()
    _HTTP_CLIENT = None


def _normalize_openai_base(base_url: str) -> str:
    raw = base_url.strip().rstrip("/")
    if not raw:
        raise ProviderError("L'URL du serveur est vide.")
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ProviderError(f"URL du serveur invalide : {raw}")
    path = parsed.path.rstrip("/")
    if not path:
        path = "/v1"
    elif not (path.endswith(("/v1", "/openai")) or "/v1/" in path or "/api/" in path):
        path = f"{path}/v1"
    return urlunparse(parsed._replace(path=path)).rstrip("/")


def _safe_json(resp: httpx.Response, provider_label: str) -> dict[str, Any]:
    try:
        data = resp.json()
    except ValueError as exc:
        preview = resp.text[:200].strip()
        raise ProviderError(f"Réponse JSON invalide reçue depuis {provider_label} : {preview}") from exc
    if not isinstance(data, dict):
        raise ProviderError(f"Format de réponse inattendu depuis {provider_label}.")
    return data


def _resolve_gguf_path(model_name: str) -> Path | None:
    raw = model_name.strip()
    if not raw:
        return None
    candidate = Path(raw)
    if candidate.is_file():
        return candidate
    in_local = storage.MODELS_LOCAL_DIR / raw
    if in_local.is_file():
        return in_local
    return candidate


def _list_local_gguf_files() -> list[str]:
    if not storage.MODELS_LOCAL_DIR.exists():
        return []
    return sorted(p.name for p in storage.MODELS_LOCAL_DIR.rglob("*.gguf") if p.is_file())


async def chat_with_model(
    model_cfg: dict[str, Any],
    messages: list[dict[str, Any]],
    temperature: float = 0.7,
) -> str:
    """Send a chat completion request to the configured model provider."""
    provider = model_cfg.get("provider", "mock")

    if provider == "mock":
        return _mock_chat(messages)
    if provider == "ollama":
        return await _ollama_chat(model_cfg, messages, temperature)
    if provider == "openai_compatible":
        return await _openai_chat(model_cfg, messages, temperature)
    if provider == "local_gguf":
        return await _local_gguf_chat(model_cfg, messages, temperature)

    raise ProviderError(f"Fournisseur inconnu : {provider}")


async def stream_chat_with_model(
    model_cfg: dict[str, Any],
    messages: list[dict[str, Any]],
    temperature: float = 0.7,
) -> AsyncIterator[str]:
    """Stream chat completion text chunks from the configured provider."""
    provider = model_cfg.get("provider", "mock")

    if provider == "mock":
        reply = _mock_chat(messages)
        for i in range(0, len(reply), 24):
            yield reply[i : i + 24]
            await asyncio.sleep(0.01)
        return

    if provider == "ollama":
        async for chunk in _ollama_stream(model_cfg, messages, temperature):
            yield chunk
        return

    if provider == "openai_compatible":
        async for chunk in _openai_stream(model_cfg, messages, temperature):
            yield chunk
        return

    if provider == "local_gguf":
        async for chunk in _local_gguf_stream(model_cfg, messages, temperature):
            yield chunk
        return

    raise ProviderError(f"Fournisseur inconnu : {provider}")


async def _ollama_chat(
    model_cfg: dict[str, Any],
    messages: list[dict[str, Any]],
    temperature: float,
) -> str:
    base_url = (model_cfg.get("base_url") or "http://localhost:11434").strip().rstrip("/")
    model_name = (model_cfg.get("model_name") or "").strip()
    if not model_name:
        raise ProviderError("Le nom du modèle Ollama est requis.")

    payload = {
        "model": model_name,
        "messages": _to_ollama_messages(messages),
        "stream": False,
        "options": {"temperature": temperature},
    }

    client = _get_http_client()
    try:
        resp = await client.post(f"{base_url}/api/chat", json=payload)
    except httpx.ConnectError as exc:
        raise ProviderError(
            f"Impossible de joindre Ollama sur {base_url}. Vérifiez qu'Ollama est lancé (ollama serve)."
        ) from exc
    except httpx.HTTPError as exc:
        raise ProviderError(f"Erreur réseau Ollama : {exc}") from exc

    if resp.status_code >= 400:
        raise ProviderError(f"Ollama a renvoyé une erreur ({resp.status_code}) : {resp.text[:300]}")

    data = _safe_json(resp, "Ollama")
    content = data.get("message", {}).get("content", "")
    if not content:
        raise ProviderError("Réponse vide reçue depuis Ollama.")
    _record_ollama_usage(data)
    return content


async def _ollama_stream(
    model_cfg: dict[str, Any],
    messages: list[dict[str, Any]],
    temperature: float,
) -> AsyncIterator[str]:
    base_url = (model_cfg.get("base_url") or "http://localhost:11434").strip().rstrip("/")
    model_name = (model_cfg.get("model_name") or "").strip()
    if not model_name:
        raise ProviderError("Le nom du modèle Ollama est requis.")

    payload = {
        "model": model_name,
        "messages": _to_ollama_messages(messages),
        "stream": True,
        "options": {"temperature": temperature},
    }

    client = _get_http_client()
    emitted = False
    try:
        async with client.stream("POST", f"{base_url}/api/chat", json=payload) as resp:
            if resp.status_code >= 400:
                body = (await resp.aread()).decode("utf-8", errors="replace")
                raise ProviderError(f"Ollama a renvoyé une erreur ({resp.status_code}) : {body[:300]}")

            async for line in resp.aiter_lines():
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except ValueError:
                    continue
                if data.get("error"):
                    raise ProviderError(f"Ollama erreur : {data['error']}")
                token = data.get("message", {}).get("content", "")
                if token:
                    emitted = True
                    yield token
                if data.get("done"):
                    _record_ollama_usage(data)
    except httpx.ConnectError as exc:
        raise ProviderError(
            f"Impossible de joindre Ollama sur {base_url}. Vérifiez qu'Ollama est lancé (ollama serve)."
        ) from exc
    except httpx.HTTPError as exc:
        raise ProviderError(f"Erreur réseau Ollama : {exc}") from exc

    if not emitted:
        raise ProviderError("Réponse vide reçue depuis Ollama.")


def _record_ollama_usage(data: dict[str, Any]) -> None:
    duration = data.get("eval_duration")
    record_usage(
        data.get("prompt_eval_count"),
        data.get("eval_count"),
        (duration / 1e9) if isinstance(duration, (int, float)) else None,
    )


async def _openai_chat(
    model_cfg: dict[str, Any],
    messages: list[dict[str, Any]],
    temperature: float,
) -> str:
    base_url = _normalize_openai_base(model_cfg.get("base_url", ""))
    model_name = (model_cfg.get("model_name") or "").strip()
    api_key = (model_cfg.get("api_key") or "").strip()

    if not model_name:
        raise ProviderError("Le nom du modèle serveur est requis.")

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model_name,
        "messages": _to_openai_messages(messages),
        "temperature": temperature,
    }

    client = _get_http_client()
    try:
        resp = await client.post(f"{base_url}/chat/completions", headers=headers, json=payload)
    except httpx.ConnectError as exc:
        raise ProviderError(f"Impossible de joindre le serveur : {base_url}") from exc
    except httpx.HTTPError as exc:
        raise ProviderError(f"Erreur réseau serveur : {exc}") from exc

    if resp.status_code >= 400:
        raise ProviderError(f"Le serveur a renvoyé une erreur ({resp.status_code}) : {resp.text[:300]}")

    data = _safe_json(resp, "serveur OpenAI-compatible")
    choices = data.get("choices") or []
    if not choices:
        raise ProviderError("Aucune réponse retournée par le serveur.")
    content = choices[0].get("message", {}).get("content", "")
    usage = data.get("usage") or {}
    record_usage(usage.get("prompt_tokens"), usage.get("completion_tokens"))
    return content or ""


async def _openai_stream(
    model_cfg: dict[str, Any],
    messages: list[dict[str, Any]],
    temperature: float,
) -> AsyncIterator[str]:
    try:
        async for chunk in _openai_stream_once(model_cfg, messages, temperature, include_usage=True):
            yield chunk
        return
    except _StreamOptionsRejected:
        pass  # vieux serveur : on réessaie sans demander les statistiques
    async for chunk in _openai_stream_once(model_cfg, messages, temperature, include_usage=False):
        yield chunk


async def _openai_stream_once(
    model_cfg: dict[str, Any],
    messages: list[dict[str, Any]],
    temperature: float,
    include_usage: bool,
) -> AsyncIterator[str]:
    base_url = _normalize_openai_base(model_cfg.get("base_url", ""))
    model_name = (model_cfg.get("model_name") or "").strip()
    api_key = (model_cfg.get("api_key") or "").strip()

    if not model_name:
        raise ProviderError("Le nom du modèle serveur est requis.")

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model_name,
        "messages": _to_openai_messages(messages),
        "temperature": temperature,
        "stream": True,
    }
    if include_usage:
        payload["stream_options"] = {"include_usage": True}

    client = _get_http_client()
    emitted = False
    try:
        async with client.stream("POST", f"{base_url}/chat/completions", headers=headers, json=payload) as resp:
            if resp.status_code >= 400:
                body = (await resp.aread()).decode("utf-8", errors="replace")
                if include_usage and resp.status_code in (400, 422) and (
                    "stream_options" in body or "include_usage" in body
                ):
                    raise _StreamOptionsRejected(body[:200])
                raise ProviderError(f"Le serveur a renvoyé une erreur ({resp.status_code}) : {body[:300]}")

            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if raw == "[DONE]":
                    break
                try:
                    data = json.loads(raw)
                except ValueError:
                    continue
                usage = data.get("usage")
                if isinstance(usage, dict):
                    record_usage(usage.get("prompt_tokens"), usage.get("completion_tokens"))
                choices = data.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                token = delta.get("content") or ""
                if token:
                    emitted = True
                    yield token
    except httpx.ConnectError as exc:
        raise ProviderError(f"Impossible de joindre le serveur : {base_url}") from exc
    except httpx.HTTPError as exc:
        raise ProviderError(f"Erreur réseau serveur : {exc}") from exc

    if not emitted:
        raise ProviderError("Aucune réponse retournée par le serveur.")


def _require_gguf(model_cfg: dict[str, Any]) -> tuple[Path, int]:
    if importlib.util.find_spec("llama_cpp") is None:
        raise ProviderError(
            "Le moteur GGUF direct (`llama-cpp-python`) n'est pas installé. "
            "Installez `llama-cpp-python` ou utilisez LM Studio / Ollama / llama-server via le fournisseur `openai_compatible`."
        )

    gguf_path = _resolve_gguf_path(model_cfg.get("model_name", ""))
    if gguf_path is None or not gguf_path.is_file():
        raise ProviderError(
            f"Fichier GGUF introuvable : {model_cfg.get('model_name') or '(non renseigné)'}. "
            "Indiquez un chemin valide vers un fichier .gguf ou placez-le dans models_locaux/."
        )
    return gguf_path, _gguf_n_ctx()


def _get_gguf_model(gguf_path: Path, n_ctx: int, n_gpu_layers: int = 0) -> tuple[Any, threading.Lock]:
    """Loaded model + lock: llama_cpp is not thread-safe and one model stays in memory."""
    key = f"{gguf_path.resolve()}|{n_ctx}|gpu{n_gpu_layers}"
    with _GGUF_LOAD_LOCK:
        entry = _GGUF_CACHE.get(key)
        if entry is None:
            from llama_cpp import Llama  # type: ignore

            _GGUF_CACHE.clear()  # un seul modèle en mémoire à la fois
            with _GGUF_STATE_LOCK:
                _GGUF_LOADED_PATHS.clear()
            entry = (
                Llama(model_path=str(gguf_path.resolve()), n_ctx=n_ctx, n_gpu_layers=n_gpu_layers, verbose=False),
                threading.Lock(),
            )
            _GGUF_CACHE[key] = entry
            with _GGUF_STATE_LOCK:
                _GGUF_LOADED_PATHS.add(str(gguf_path.resolve()))
        return entry


def is_gguf_loaded(gguf_path: Path) -> bool:
    with _GGUF_STATE_LOCK:
        return str(gguf_path.resolve()) in _GGUF_LOADED_PATHS


def _format_gguf_diagnostic(report: dict[str, Any]) -> str:
    checks = report.get("checks") or []
    summary = (report.get("model") or {}).get("summary") or ""
    shown = [c for c in checks if c.get("level") in ("bad", "warn")]
    if not shown:
        shown = [c for c in checks if c.get("level") != "ok"]
    if not summary and not shown:
        return ""
    lines = ["Diagnostic du fichier GGUF :"]
    if summary:
        lines.append(summary)
    icons = {"bad": "❌", "warn": "⚠️", "info": "ℹ️"}
    for check in shown:
        lines.append(f"{icons.get(check.get('level', ''), 'ℹ️')} {check.get('text', '')}".strip())
    return "\n".join(lines)


async def _gguf_error(exc: Exception, n_ctx: int, gguf_path: Path | None = None) -> ProviderError:
    message = str(exc)
    lower = message.lower()
    if "context window" in lower:
        return ProviderError(
            f"La conversation dépasse la taille de contexte du modèle ({n_ctx} tokens). "
            "Augmentez « Taille du contexte GGUF » dans Tâches & Réglages, ou démarrez une nouvelle discussion."
        )
    if "failed to load model" in lower or "error loading model" in lower:
        error = (
            f"Impossible de charger le modèle GGUF : {message}. "
            "Le fichier est peut-être incomplet (ou c'est un module auxiliaire MTP/draft, pas un modèle complet), "
            "ou son architecture ou son type de quantification est plus récent que le moteur `llama-cpp-python` installé : "
            "mettez-le à jour, ou servez le modèle avec un `llama-server` récent et ajoutez-le via le fournisseur « API compatible OpenAI »."
        )
        if gguf_path is not None:
            try:
                report = await model_compat.check_gguf_path(gguf_path)
            except Exception:  # noqa: BLE001 - le diagnostic est facultatif
                report = None
            diagnostic = _format_gguf_diagnostic(report) if report else ""
            if diagnostic:
                error = f"{error}\n\n{diagnostic}"
        return ProviderError(error)
    return ProviderError(f"Erreur d'exécution GGUF : {message}")


async def _local_gguf_chat(
    model_cfg: dict[str, Any],
    messages: list[dict[str, str]],
    temperature: float,
) -> str:
    gguf_path, n_ctx = _require_gguf(model_cfg)
    n_gpu_layers = _gguf_gpu_layers()

    def _run_gguf() -> str:
        llm, lock = _get_gguf_model(gguf_path, n_ctx, n_gpu_layers)
        started = time.monotonic()
        with lock:
            out = llm.create_chat_completion(messages=messages, temperature=temperature)
        usage = out.get("usage") or {}
        record_usage(usage.get("prompt_tokens"), usage.get("completion_tokens"), time.monotonic() - started)
        return out["choices"][0]["message"]["content"] or ""

    try:
        return await asyncio.to_thread(_run_gguf)
    except Exception as exc:
        raise await _gguf_error(exc, n_ctx, gguf_path) from exc


async def _local_gguf_stream(
    model_cfg: dict[str, Any],
    messages: list[dict[str, str]],
    temperature: float,
) -> AsyncIterator[str]:
    """Stream tokens from a local GGUF model (llama_cpp is blocking: a thread feeds an asyncio queue)."""
    gguf_path, n_ctx = _require_gguf(model_cfg)
    n_gpu_layers = _gguf_gpu_layers()
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
    stop = threading.Event()

    def _put(item: tuple[str, Any]) -> None:
        # boucle fermée (arrêt de l'application) : le résultat est simplement ignoré
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(queue.put_nowait, item)

    def _produce() -> None:
        try:
            llm, lock = _get_gguf_model(gguf_path, n_ctx, n_gpu_layers)
            with lock:
                stream = llm.create_chat_completion(messages=messages, temperature=temperature, stream=True)
                for chunk in stream:
                    if stop.is_set():
                        break
                    choices = chunk.get("choices") or []
                    delta = (choices[0].get("delta") or {}) if choices else {}
                    token = delta.get("content") or ""
                    if token:
                        _put(("token", token))
        except Exception as exc:
            _put(("error", exc))
        finally:
            _put(("end", None))

    threading.Thread(target=_produce, name="baub-gguf-stream", daemon=True).start()
    emitted = False
    try:
        while True:
            kind, payload = await queue.get()
            if kind == "end":
                break
            if kind == "error":
                raise await _gguf_error(payload, n_ctx, gguf_path)
            emitted = True
            yield payload
    finally:
        stop.set()  # génération interrompue : le thread s'arrête au prochain token
    if not emitted:
        raise ProviderError("Réponse vide reçue du modèle GGUF.")


def _gguf_n_ctx() -> int:
    try:
        value = int(storage.get_config().get("gguf_context_size", DEFAULT_GGUF_CONTEXT))
    except (TypeError, ValueError):
        value = DEFAULT_GGUF_CONTEXT
    return max(512, min(value, 131072))


def _gguf_gpu_layers() -> int:
    """GPU layers from config: 0 when disabled or when the engine has no GPU offload, negative = all layers."""
    try:
        value = int(storage.get_config().get("gguf_gpu_layers", DEFAULT_GGUF_GPU_LAYERS))
    except (TypeError, ValueError):
        value = DEFAULT_GGUF_GPU_LAYERS
    if value == 0 or not model_compat.llama_gpu_support():
        return 0
    return max(-1, min(value, 512))


def get_context_limit(model_cfg: dict[str, Any]) -> int | None:
    """Context window size in tokens when it is known (GGUF, detected Ollama model), otherwise None."""
    provider = model_cfg.get("provider")
    if provider == "local_gguf":
        return _gguf_n_ctx()
    if provider == "ollama":
        cached = _ollama_context_cache.get(_ollama_context_key(model_cfg))
        if cached:
            return cached[1]
    return None


def _ollama_context_key(model_cfg: dict[str, Any]) -> str:
    base_url = (model_cfg.get("base_url") or "http://localhost:11434").strip().rstrip("/")
    return f"{base_url}|{(model_cfg.get('model_name') or '').strip()}"


def _parse_ollama_context(data: dict[str, Any]) -> int | None:
    """Context window from Ollama /api/show: configured num_ctx first, else the model's trained length."""
    params = data.get("parameters")
    if isinstance(params, str):
        for line in params.splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0] == "num_ctx":
                try:
                    value = int(parts[1])
                except ValueError:
                    break
                return value if value > 0 else None
    info = data.get("model_info")
    if isinstance(info, dict):
        arch = info.get("general.architecture")
        value = info.get(f"{arch}.context_length") if isinstance(arch, str) and arch else None
        if not isinstance(value, int) or value <= 0:
            value = next(
                (v for k, v in info.items() if k.endswith(".context_length") and isinstance(v, int) and v > 0),
                None,
            )
        if value:
            return value
    return None


async def refresh_context_limit(model_cfg: dict[str, Any]) -> int | None:
    """Learn the context window of a model when the provider exposes it (Ollama /api/show, cached)."""
    if model_cfg.get("provider") != "ollama":
        return get_context_limit(model_cfg)
    model_name = (model_cfg.get("model_name") or "").strip()
    if not model_name:
        return None
    key = _ollama_context_key(model_cfg)
    now = time.monotonic()
    cached = _ollama_context_cache.get(key)
    if cached:
        ttl = _OLLAMA_CONTEXT_TTL if cached[1] else _OLLAMA_CONTEXT_FAIL_TTL
        if now - cached[0] < ttl:
            return cached[1]
    base_url = (model_cfg.get("base_url") or "http://localhost:11434").strip().rstrip("/")
    value: int | None = None
    try:
        client = _get_http_client()
        resp = await client.post(
            f"{base_url}/api/show",
            json={"model": model_name, "name": model_name},
            timeout=httpx.Timeout(3.0, connect=2.0),
        )
        if resp.status_code < 400:
            data = resp.json()
            if isinstance(data, dict):
                value = _parse_ollama_context(data)
    except (httpx.HTTPError, ValueError):
        value = None
    _ollama_context_cache[key] = (now, value)
    return value


# --- Native tool calling (Ollama / OpenAI-compatible) ---------------------------------------


def supports_native_tools(model_cfg: dict[str, Any]) -> bool:
    return model_cfg.get("provider") in ("ollama", "openai_compatible")


VISION_PROVIDERS = frozenset({"ollama", "openai_compatible", "mock"})


def supports_vision(model_cfg: dict[str, Any]) -> bool:
    """Providers able to receive image attachments (multimodal models)."""
    return model_cfg.get("provider") in VISION_PROVIDERS


def _parse_tool_arguments(raw: Any) -> dict[str, Any] | None:
    """Arguments of a tool call as a dict, or None when they are not valid JSON."""
    if isinstance(raw, dict):
        return raw
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}
    if isinstance(raw, str):
        try:
            value = json.loads(raw)
        except ValueError:
            return None
        return value if isinstance(value, dict) else None
    return None


def _to_ollama_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            out.append(
                {
                    "role": "assistant",
                    "content": m.get("content") or "",
                    "tool_calls": [
                        {"function": {"name": c["name"], "arguments": c.get("arguments") or {}}}
                        for c in m["tool_calls"]
                    ],
                }
            )
        elif m.get("role") == "tool":
            out.append({"role": "tool", "tool_name": m.get("name", ""), "content": str(m.get("content", ""))})
        else:
            entry: dict[str, Any] = {"role": m["role"], "content": m.get("content", "")}
            images = m.get("images")
            if m.get("role") == "user" and isinstance(images, list):
                data = [str(img["data"]) for img in images if isinstance(img, dict) and img.get("data")]
                if data:
                    entry["images"] = data
            out.append(entry)
    return out


def _openai_content(m: dict[str, Any]) -> Any:
    """OpenAI message content: text only, or text + image_url parts for multimodal messages."""
    content = m.get("content", "")
    images = m.get("images")
    if m.get("role") != "user" or not isinstance(images, list) or not images:
        return content
    parts: list[dict[str, Any]] = []
    if content:
        parts.append({"type": "text", "text": content})
    for img in images:
        if not isinstance(img, dict) or not img.get("data"):
            continue
        mime = str(img.get("mime") or "image/png")
        parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{img['data']}"}})
    return parts or content


def _to_openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            out.append(
                {
                    "role": "assistant",
                    "content": m.get("content") or "",
                    "tool_calls": [
                        {
                            "id": c["id"],
                            "type": "function",
                            "function": {
                                "name": c["name"],
                                "arguments": json.dumps(c.get("arguments") or {}, ensure_ascii=False),
                            },
                        }
                        for c in m["tool_calls"]
                    ],
                }
            )
        elif m.get("role") == "tool":
            out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": str(m.get("content", ""))})
        else:
            out.append({"role": m["role"], "content": _openai_content(m)})
    return out


async def stream_chat_with_tools(
    model_cfg: dict[str, Any],
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    temperature: float = 0.7,
) -> AsyncIterator[tuple[str, Any]]:
    """Chat with native tool calling.

    Yields ("token", text) while the answer streams, then always ends with
    ("tool_calls", [{"id", "name", "arguments", "raw_arguments"}, ...]) (possibly empty).
    Raises NativeToolsUnsupported when the model/server cannot do tool calling.
    """
    provider = model_cfg.get("provider")
    if provider == "ollama":
        async for event in _ollama_tools_stream(model_cfg, messages, tools, temperature):
            yield event
        return
    if provider == "openai_compatible":
        async for event in _openai_tools_stream(model_cfg, messages, tools, temperature):
            yield event
        return
    raise NativeToolsUnsupported(f"Appel d'outils natif non disponible pour le fournisseur « {provider} ».")


async def _ollama_tools_stream(
    model_cfg: dict[str, Any],
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    temperature: float,
) -> AsyncIterator[tuple[str, Any]]:
    base_url = (model_cfg.get("base_url") or "http://localhost:11434").strip().rstrip("/")
    model_name = (model_cfg.get("model_name") or "").strip()
    if not model_name:
        raise ProviderError("Le nom du modèle Ollama est requis.")

    payload = {
        "model": model_name,
        "messages": _to_ollama_messages(messages),
        "tools": tools,
        "stream": True,
        "options": {"temperature": temperature},
    }

    client = _get_http_client()
    calls: list[dict[str, Any]] = []
    emitted = False
    try:
        async with client.stream("POST", f"{base_url}/api/chat", json=payload) as resp:
            if resp.status_code >= 400:
                body = (await resp.aread()).decode("utf-8", errors="replace")
                if resp.status_code == 400 and "tool" in body.lower():
                    raise NativeToolsUnsupported(body[:200])
                raise ProviderError(f"Ollama a renvoyé une erreur ({resp.status_code}) : {body[:300]}")

            async for line in resp.aiter_lines():
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except ValueError:
                    continue
                if data.get("error"):
                    if "tool" in str(data["error"]).lower() and not emitted and not calls:
                        raise NativeToolsUnsupported(str(data["error"])[:200])
                    raise ProviderError(f"Ollama erreur : {data['error']}")
                message = data.get("message") or {}
                token = message.get("content") or ""
                if token:
                    emitted = True
                    yield ("token", token)
                for tc in message.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    raw = fn.get("arguments")
                    calls.append(
                        {
                            "id": tc.get("id") or f"call_{uuid_hex()}",
                            "name": str(fn.get("name", "")),
                            "arguments": _parse_tool_arguments(raw),
                            "raw_arguments": raw if isinstance(raw, str) else json.dumps(raw or {}, ensure_ascii=False),
                        }
                    )
                if data.get("done"):
                    _record_ollama_usage(data)
    except httpx.ConnectError as exc:
        raise ProviderError(
            f"Impossible de joindre Ollama sur {base_url}. Vérifiez qu'Ollama est lancé (ollama serve)."
        ) from exc
    except httpx.HTTPError as exc:
        raise ProviderError(f"Erreur réseau Ollama : {exc}") from exc

    if not emitted and not calls:
        raise ProviderError("Réponse vide reçue depuis Ollama.")
    yield ("tool_calls", calls)


async def _openai_tools_stream(
    model_cfg: dict[str, Any],
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    temperature: float,
) -> AsyncIterator[tuple[str, Any]]:
    try:
        async for event in _openai_tools_stream_once(model_cfg, messages, tools, temperature, include_usage=True):
            yield event
        return
    except _StreamOptionsRejected:
        pass
    async for event in _openai_tools_stream_once(model_cfg, messages, tools, temperature, include_usage=False):
        yield event


async def _openai_tools_stream_once(
    model_cfg: dict[str, Any],
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    temperature: float,
    include_usage: bool,
) -> AsyncIterator[tuple[str, Any]]:
    base_url = _normalize_openai_base(model_cfg.get("base_url", ""))
    model_name = (model_cfg.get("model_name") or "").strip()
    api_key = (model_cfg.get("api_key") or "").strip()
    if not model_name:
        raise ProviderError("Le nom du modèle serveur est requis.")

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload: dict[str, Any] = {
        "model": model_name,
        "messages": _to_openai_messages(messages),
        "tools": tools,
        "temperature": temperature,
        "stream": True,
    }
    if include_usage:
        payload["stream_options"] = {"include_usage": True}

    client = _get_http_client()
    slots: dict[int, dict[str, str]] = {}
    emitted = False
    try:
        async with client.stream("POST", f"{base_url}/chat/completions", headers=headers, json=payload) as resp:
            if resp.status_code >= 400:
                body = (await resp.aread()).decode("utf-8", errors="replace")
                if include_usage and resp.status_code in (400, 422) and (
                    "stream_options" in body or "include_usage" in body
                ):
                    raise _StreamOptionsRejected(body[:200])
                if resp.status_code in (400, 422, 501) and "tool" in body.lower():
                    raise NativeToolsUnsupported(body[:200])
                raise ProviderError(f"Le serveur a renvoyé une erreur ({resp.status_code}) : {body[:300]}")

            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if raw == "[DONE]":
                    break
                try:
                    data = json.loads(raw)
                except ValueError:
                    continue
                usage = data.get("usage")
                if isinstance(usage, dict):
                    record_usage(usage.get("prompt_tokens"), usage.get("completion_tokens"))
                choices = data.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                token = delta.get("content") or ""
                if token:
                    emitted = True
                    yield ("token", token)
                for tc in delta.get("tool_calls") or []:
                    slot = slots.setdefault(int(tc.get("index", 0)), {"id": "", "name": "", "args": ""})
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name") and not slot["name"]:
                        slot["name"] = fn["name"]
                    if fn.get("arguments"):
                        slot["args"] += fn["arguments"]
    except httpx.ConnectError as exc:
        raise ProviderError(f"Impossible de joindre le serveur : {base_url}") from exc
    except httpx.HTTPError as exc:
        raise ProviderError(f"Erreur réseau serveur : {exc}") from exc

    calls = [
        {
            "id": slot["id"] or f"call_{uuid_hex()}",
            "name": slot["name"],
            "arguments": _parse_tool_arguments(slot["args"]),
            "raw_arguments": slot["args"],
        }
        for _, slot in sorted(slots.items())
        if slot["name"]
    ]
    if not emitted and not calls:
        raise ProviderError("Aucune réponse retournée par le serveur.")
    yield ("tool_calls", calls)


def uuid_hex() -> str:
    import uuid

    return uuid.uuid4().hex[:10]


def _normalize_ollama_base(base_url: str) -> str:
    raw = (base_url or "").strip().rstrip("/")
    if not raw:
        return "http://localhost:11434"
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"URL Ollama invalide : {raw} (ex: http://localhost:11434)")
    if parsed.username or parsed.password:
        raise ValueError("URL Ollama invalide : identifiants non autorisés dans l'URL.")
    return raw


async def list_ollama_models(base_url: str = "") -> list[dict[str, Any]]:
    """List models installed in an Ollama server (GET /api/tags)."""
    base = _normalize_ollama_base(base_url)
    try:
        async with httpx.AsyncClient(timeout=8.0, follow_redirects=True) as client:
            resp = await client.get(f"{base}/api/tags")
    except httpx.HTTPError as exc:
        raise ProviderError(
            f"Impossible de joindre Ollama sur {base}. Vérifiez qu'Ollama est lancé (ollama serve)."
        ) from exc
    if resp.status_code >= 400:
        raise ProviderError(f"Ollama a répondu HTTP {resp.status_code} sur {base}.")
    data = _safe_json(resp, "Ollama")
    raw_models = data.get("models", [])
    models: list[dict[str, Any]] = []
    for item in raw_models if isinstance(raw_models, list) else []:
        if not isinstance(item, dict) or not item.get("name"):
            continue
        details = item.get("details") if isinstance(item.get("details"), dict) else {}
        size = item.get("size")
        models.append(
            {
                "name": str(item["name"]),
                "size_bytes": size if isinstance(size, int) else None,
                "parameter_size": str(details.get("parameter_size") or ""),
                "quantization": str(details.get("quantization_level") or ""),
                "family": str(details.get("family") or ""),
                "modified_at": str(item.get("modified_at") or ""),
            }
        )
    return models


async def list_openai_models(base_url: str, api_key: str = "") -> list[dict[str, Any]]:
    """List models exposed by an OpenAI-compatible server (GET /models)."""
    try:
        base = _normalize_openai_base(base_url)
    except ProviderError as exc:
        raise ValueError(str(exc)) from exc
    headers = {}
    key = (api_key or "").strip()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    try:
        async with httpx.AsyncClient(timeout=8.0, follow_redirects=True) as client:
            resp = await client.get(f"{base}/models", headers=headers)
    except httpx.HTTPError as exc:
        raise ProviderError(f"Impossible de joindre le serveur : {base}") from exc
    if resp.status_code >= 400:
        raise ProviderError(f"Le serveur a répondu HTTP {resp.status_code} sur {base}.")
    data = _safe_json(resp, "serveur OpenAI-compatible").get("data", [])
    models: list[dict[str, Any]] = []
    for item in data if isinstance(data, list) else []:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        models.append(
            {
                "name": str(item["id"]),
                "size_bytes": None,
                "parameter_size": "",
                "quantization": "",
                "owner": str(item.get("owned_by") or item.get("owner") or ""),
            }
        )
    return models[:200]


async def test_connection(model_cfg: dict[str, Any]) -> dict[str, Any]:
    """Verify connectivity to a configured provider and optionally return available models."""
    provider = model_cfg.get("provider", "mock")

    if provider == "mock":
        return {"ok": True, "message": "Mode démo hors-ligne prêt.", "available_models": ["demo-assistant"]}

    if provider == "ollama":
        try:
            models = [m["name"] for m in await list_ollama_models(model_cfg.get("base_url") or "")]
        except (ProviderError, ValueError) as exc:
            return {"ok": False, "message": str(exc), "available_models": []}
        return {
            "ok": True,
            "message": f"Ollama connecté ({len(models)} modèle(s) trouvé(s)).",
            "available_models": models,
        }

    if provider == "openai_compatible":
        try:
            base_url = _normalize_openai_base(model_cfg.get("base_url", ""))
        except ProviderError as exc:
            return {"ok": False, "message": str(exc), "available_models": []}

        headers = {}
        api_key = (model_cfg.get("api_key") or "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(f"{base_url}/models", headers=headers)
            if resp.status_code >= 400:
                return {"ok": False, "message": f"Erreur HTTP {resp.status_code} : {resp.text[:200]}", "available_models": []}
            data = _safe_json(resp, "serveur OpenAI-compatible").get("data", [])
            models = [m.get("id") for m in data if isinstance(m, dict) and m.get("id")]
            return {
                "ok": True,
                "message": f"Serveur connecté ({len(models)} modèle(s) listé(s)).",
                "available_models": models[:50],
            }
        except Exception as exc:
            return {"ok": False, "message": f"Serveur inaccessible : {exc}", "available_models": []}

    if provider == "local_gguf":
        local_files = _list_local_gguf_files()
        gguf_path = _resolve_gguf_path(model_cfg.get("model_name", ""))
        has_llama_cpp = importlib.util.find_spec("llama_cpp") is not None
        if gguf_path is not None and gguf_path.is_file():
            if has_llama_cpp:
                return {
                    "ok": True,
                    "message": f"Fichier GGUF trouvé ({gguf_path.name}) et llama-cpp-python prêt.",
                    "available_models": local_files or [str(gguf_path)],
                }
            return {
                "ok": False,
                "message": (
                    f"Fichier GGUF trouvé ({gguf_path.name}), mais `llama-cpp-python` n'est pas installé. "
                    "Installez-le ou utilisez LM Studio / Ollama en mode `openai_compatible`."
                ),
                "available_models": local_files,
            }
        return {
            "ok": False,
            "message": "Fichier .gguf introuvable ou non renseigné.",
            "available_models": local_files,
        }

    return {"ok": False, "message": f"Fournisseur non supporté : {provider}", "available_models": []}


def _mock_chat(messages: list[dict[str, Any]]) -> str:
    """Offline demo assistant so the UI, agent loop, and plugins work out-of-the-box."""
    system_text = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "system")
    is_agent = "<tool_call>" in system_text
    last_msg = str(messages[-1].get("content", "")) if messages else ""
    last_lower = last_msg.lower()
    last_images = messages[-1].get("images") if messages else None
    image_count = len(last_images) if isinstance(last_images, list) else 0

    if is_agent and last_msg.startswith("Résultat de l'outil"):
        return f"[Mode Démo] Tâche terminée.\n\n{last_msg}"

    if is_agent:
        # Avoid triggering calculator on simple dates like 17/12/2026 unless asked to calculate
        is_date_only = bool(re.fullmatch(r"\s*\d{1,2}/\d{1,2}/\d{2,4}\s*", last_msg))
        math_match = re.search(r"([\(0-9][0-9\s\+\-\*/\(\)\.%]+)", last_msg)
        has_math_keyword = any(k in last_lower for k in ["calcul", "combien", "résous", "resous", "="])
        if math_match and not is_date_only and (
            has_math_keyword or any(op in math_match.group(1) for op in ["+", "*", "/"])
        ):
            expr = math_match.group(1).strip()
            return f'<tool_call>{json.dumps({"name": "calculate", "arguments": {"expression": expr}})}</tool_call>'

        if "note" in last_lower or "tâche" in last_lower or "tache" in last_lower or "todo" in last_lower:
            if any(k in last_lower for k in ["ajoute", "crée", "cree", "nouvelle", "enregistre"]):
                return (
                    "<tool_call>"
                    + json.dumps(
                        {"name": "add_note", "arguments": {"title": last_msg[:60], "content": last_msg}},
                        ensure_ascii=False,
                    )
                    + "</tool_call>"
                )
            return '<tool_call>{"name": "list_notes", "arguments": {}}</tool_call>'

        if "fichier" in last_lower or "workspace" in last_lower or "dossier" in last_lower:
            return '<tool_call>{"name": "list_files", "arguments": {}}</tool_call>'

    image_note = f"[Mode Démo] {image_count} image(s) reçue(s) en pièce jointe.\n\n" if image_count else ""
    return (
        f"{image_note}[Mode Démo hors-ligne] Vous avez dit : « {last_msg} ».\n\n"
        "Pour utiliser une vraie IA :\n"
        "- Local : lancez Ollama (`ollama serve`) et sélectionnez un modèle Ollama dans **Modèles & Serveurs**.\n"
        "- Serveur : ajoutez votre URL API et clé dans **Modèles & Serveurs**."
    )
