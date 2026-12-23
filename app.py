"""FastAPI backend for Baub LLM."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import html
import json
import logging
import logging.handlers
import os
import re
import threading
import uuid
import webbrowser
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import attachments
import backup
import context_summary
import journal
import memory_store
import model_compat
import storage
import update_check
import voice
from agent import broker, run_agent_chat, run_agent_stream
from model_downloader import (
    DownloadError,
    delete_local_model_file,
    download_manager,
    inspect_model_source,
    list_local_model_files,
    search_huggingface_models,
)
from plugin_manager import plugin_manager
from providers import (
    ProviderError,
    chat_with_model,
    close_http_client,
    get_context_limit,
    is_gguf_loaded,
    list_ollama_models,
    list_openai_models,
    refresh_context_limit,
    supports_vision,
    test_connection,
)
from usage import summarize_usage

STATIC_DIR = storage.BUNDLE_DIR / "static"

log = logging.getLogger("baub")

_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
_EXTRA_HOSTS = {h.strip().lower() for h in os.environ.get("BAUB_ALLOWED_HOSTS", "").split(",") if h.strip()}
ALLOWED_HOSTS = _LOCAL_HOSTS | _EXTRA_HOSTS


def setup_logging() -> None:
    """Log to data/baub.log (rotating) and to the console."""
    root = logging.getLogger()
    if any(getattr(h, "_baub", False) for h in root.handlers):
        return
    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s : %(message)s")

    console = logging.StreamHandler()
    console.setFormatter(fmt)
    console._baub = True  # type: ignore[attr-defined]
    root.addHandler(console)

    try:
        storage.DATA_DIR.mkdir(parents=True, exist_ok=True)
        file_handler = logging.handlers.RotatingFileHandler(
            storage.DATA_DIR / "baub.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8"
        )
        file_handler.setFormatter(fmt)
        file_handler._baub = True  # type: ignore[attr-defined]
        root.addHandler(file_handler)
    except OSError:
        pass
    logging.getLogger("httpx").setLevel(logging.WARNING)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    storage.ensure_dirs()
    setup_logging()
    try:
        raw_conversations = storage.read_json(storage.CONVERSATIONS_FILE, [])
        had_data = isinstance(raw_conversations, list) and len(raw_conversations) > 0
        auto_backup = backup.ensure_version_backup(app.version, had_data=had_data)
        if auto_backup:
            log.info("Sauvegarde automatique avant mise à jour : %s", auto_backup["filename"])
    except Exception:  # noqa: BLE001 - la sauvegarde ne doit jamais empêcher le démarrage
        log.exception("Sauvegarde automatique de mise à jour impossible")
    download_manager.reconcile_partial_downloads()
    plugin_manager.reload()
    yield
    await close_http_client()


app = FastAPI(title="Baub LLM", version="1.12.0", lifespan=lifespan)


def _hostname(value: str) -> str:
    try:
        return (urlparse(f"//{value}").hostname or "").lower()
    except ValueError:
        return ""


@app.middleware("http")
async def local_only_guard(request: Request, call_next):
    """Protect the local server from DNS-rebinding and cross-site requests.

    The API can run tools (files, web...), so only the local machine's own pages
    may talk to it: unknown Host or Origin headers are rejected.
    """
    if _hostname(request.headers.get("host", "")) not in ALLOWED_HOSTS:
        return JSONResponse({"detail": "Hôte non autorisé."}, status_code=403)
    origin = request.headers.get("origin")
    if origin and origin != "null" and _hostname(origin.split("://", 1)[-1]) not in ALLOWED_HOSTS:
        return JSONResponse({"detail": "Origine non autorisée."}, status_code=403)
    if origin == "null" and request.method not in ("GET", "HEAD", "OPTIONS"):
        return JSONResponse({"detail": "Origine non autorisée."}, status_code=403)
    return await call_next(request)


# --- Helpers ---


def _mask_api_key(key: str) -> str:
    clean = (key or "").strip()
    if not clean:
        return ""
    if len(clean) <= 8:
        return "••••"
    return f"{clean[:3]}••••{clean[-4:]}"


def _sanitize_model(model: dict[str, Any]) -> dict[str, Any]:
    raw_key = str(model.get("api_key") or "")
    copy = dict(model)
    copy["api_key"] = ""
    copy["has_api_key"] = bool(raw_key.strip())
    copy["api_key_masked"] = _mask_api_key(raw_key)
    copy["context_limit"] = get_context_limit(model)
    return copy


def _model_uses_file(model: dict[str, Any], target: Path) -> bool:
    raw = str(model.get("model_name") or "").strip()
    if not raw:
        return False
    candidate = Path(raw)
    paths = [candidate]
    if not candidate.is_absolute():
        paths.append(storage.MODELS_LOCAL_DIR / raw)
    for path in paths:
        try:
            if path.resolve() == target:
                return True
        except OSError:
            continue
    return False


def _local_model_files_info() -> list[dict[str, Any]]:
    """Local model files for the manager: deep GGUF compatibility + configured/in-memory state."""
    files = list_local_model_files()
    system = model_compat.get_system_info()
    models = storage.get_models()
    root = storage.MODELS_LOCAL_DIR.resolve()
    for item in files:
        target = (root / item["filename"]).resolve()
        report = model_compat.check_local_file_sync(target, filename=item["filename"], system=system)
        item["compat"] = {
            "level": report["level"],
            "summary": (report.get("model") or {}).get("summary", ""),
            "issues": [c["text"] for c in report.get("checks", []) if c.get("level") in ("bad", "warn")],
        }
        item["configured_model"] = next(
            ({"id": m.get("id"), "name": m.get("name")} for m in models if _model_uses_file(m, target)),
            None,
        )
        item["in_use"] = bool(item.get("is_gguf")) and is_gguf_loaded(target)
    return files


def _public_conversations(conversations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Conversations for the interface (attachment texts removed: they stay on the server)."""
    result = []
    for conv in conversations:
        item = {
            "pinned": False,
            "archived": False,
            **{key: value for key, value in conv.items() if key != "context_summary"},
            "messages": [attachments.public_view(m) for m in conv.get("messages", [])],
        }
        summary = context_summary.valid_summary(conv)
        if summary:
            item["context_summary"] = context_summary.public_view(summary)
        result.append(item)
    return result


def _public_conversation(conv: dict[str, Any]) -> dict[str, Any]:
    return _public_conversations([conv])[0]


@dataclass
class PreparedChat:
    config: dict[str, Any]
    model_cfg: dict[str, Any]
    conv_id: str
    title: str
    history: list[dict[str, Any]]
    user_text: str
    user_images: list[dict[str, str]] | None = None
    history_summary: str = ""
    pending_summary: dict[str, Any] | None = None
    # Regenerate / edit: replaces the conversation's messages once the new reply succeeds.
    # Nothing is written to disk before that, so a provider failure leaves the history intact.
    replace_messages: list[dict[str, Any]] | None = None
    # Regenerate: previous assistant variants are kept so the user can switch between them.
    regenerate_variants: list[dict[str, Any]] | None = None


@dataclass
class _ActiveRun:
    task: asyncio.Task[Any]
    conversation_id: str | None


_ACTIVE_RUNS: dict[str, _ActiveRun] = {}


def _cancel_active_runs(run_id: str | None = None, conversation_id: str | None = None) -> list[str]:
    """Cancel active streaming runs matching the given run id or conversation id."""
    cancelled: list[str] = []
    for key, active in list(_ACTIVE_RUNS.items()):
        if run_id and key != run_id:
            continue
        if not run_id and conversation_id and active.conversation_id != conversation_id:
            continue
        if not active.task.done():
            active.task.cancel()
            cancelled.append(key)
    return cancelled


def _active_index(message: dict[str, Any], key: str, count: int) -> int:
    try:
        index = int(message.get(key))
    except (TypeError, ValueError):
        index = 0
    return index if 0 <= index < count else max(0, count - 1)


def _assistant_variant(message: dict[str, Any]) -> dict[str, Any]:
    variant: dict[str, Any] = {
        "content": str(message.get("content", "")),
        "steps": copy.deepcopy(list(message.get("steps") or [])),
        "model_name": str(message.get("model_name") or ""),
    }
    if message.get("usage"):
        variant["usage"] = copy.deepcopy(message["usage"])
    if message.get("interrupted"):
        variant["interrupted"] = True
    if message.get("created_at"):
        variant["created_at"] = message["created_at"]
    return variant


def _assistant_variants(message: dict[str, Any]) -> list[dict[str, Any]]:
    raw = message.get("variants")
    variants: list[dict[str, Any]] = []
    if isinstance(raw, list):
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            item: dict[str, Any] = {
                "content": str(entry.get("content", "")),
                "steps": copy.deepcopy(list(entry.get("steps") or [])),
                "model_name": str(entry.get("model_name") or message.get("model_name") or ""),
            }
            if entry.get("usage"):
                item["usage"] = copy.deepcopy(entry["usage"])
            if entry.get("interrupted"):
                item["interrupted"] = True
            if entry.get("created_at"):
                item["created_at"] = entry["created_at"]
            variants.append(item)
    if not variants:
        variants.append(_assistant_variant(message))
    return variants


def _apply_assistant_variant(message: dict[str, Any], variant: dict[str, Any]) -> dict[str, Any]:
    out = dict(message)
    for key in ("content", "steps", "model_name", "usage", "interrupted", "created_at"):
        out.pop(key, None)
    out.update(copy.deepcopy(variant))
    return out


def _merge_regenerated_variants(old_variants: list[dict[str, Any]], assistant_msg: dict[str, Any]) -> dict[str, Any]:
    new_variant = _assistant_variant(assistant_msg)
    all_variants = [*copy.deepcopy(old_variants), new_variant]
    merged = _apply_assistant_variant(assistant_msg, new_variant)
    merged["variants"] = all_variants
    merged["active_variant"] = len(all_variants) - 1
    return merged


def _user_branches(message: dict[str, Any]) -> list[dict[str, Any]]:
    raw = message.get("branches")
    branches: list[dict[str, Any]] = []
    if isinstance(raw, list):
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            response = entry.get("response")
            branches.append(
                {
                    "content": str(entry.get("content", "")),
                    "attachments": copy.deepcopy(list(entry.get("attachments") or [])),
                    "response": copy.deepcopy(response) if isinstance(response, dict) else None,
                }
            )
    if branches:
        return branches
    return [
        {
            "content": str(message.get("content", "")),
            "attachments": copy.deepcopy(list(message.get("attachments") or [])),
            "response": None,
        }
    ]


def _sync_branch_response(messages: list[dict[str, Any]]) -> None:
    """Keep the active user branch's stored response in sync with the following assistant message."""
    if len(messages) < 2:
        return
    if messages[-1].get("role") != "assistant" or messages[-2].get("role") != "user":
        return
    user_msg = dict(messages[-2])
    if not isinstance(user_msg.get("branches"), list) or not user_msg["branches"]:
        return
    branches = _user_branches(user_msg)
    active = _active_index(user_msg, "active_branch", len(branches))
    branches[active] = {
        **branches[active],
        "content": str(user_msg.get("content", "")),
        "attachments": copy.deepcopy(list(user_msg.get("attachments") or [])),
        "response": copy.deepcopy(messages[-1]),
    }
    user_msg["branches"] = branches
    user_msg["active_branch"] = active
    messages[-2] = user_msg


async def _prepare_chat_context(req: ChatRequest) -> PreparedChat:
    typed = req.message.strip()

    config = storage.get_config()
    models = storage.get_models()
    target_model_id = req.model_id or config.get("active_model_id")
    model_cfg = next((m for m in models if m["id"] == target_model_id), None)
    if not model_cfg:
        raise HTTPException(status_code=404, detail="Modèle sélectionné introuvable.")
    await refresh_context_limit(model_cfg)

    conversations = storage.get_conversations()
    conv = next((c for c in conversations if c["id"] == req.conversation_id), None)

    if (
        req.attachment_ids
        and not supports_vision(model_cfg)
        and attachments.ids_include_image(req.attachment_ids)
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Le fournisseur « {model_cfg.get('provider')} » ne prend pas en charge les images. "
                "Utilisez Ollama ou un serveur compatible OpenAI avec un modèle multimodal "
                "(ex. llava, qwen2.5-vl, gpt-4o), ou retirez l'image."
            ),
        )

    try:
        new_files = (
            attachments.take(req.attachment_ids, attachments.total_budget_chars(get_context_limit(model_cfg)))
            if req.attachment_ids
            else []
        )
    except attachments.AttachmentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    replace_messages: list[dict[str, Any]] | None = None
    regenerate_variants: list[dict[str, Any]] | None = None

    if req.regenerate:
        msgs = conv["messages"] if conv else []
        if len(msgs) < 2 or msgs[-1].get("role") != "assistant" or msgs[-2].get("role") != "user":
            raise HTTPException(status_code=400, detail="Rien à régénérer dans cette discussion.")
        old_assistant = msgs[-1]
        regenerate_variants = _assistant_variants(old_assistant)
        replace_messages = list(msgs[:-1])
        user_msg = msgs[-2]
        history_before = list(msgs[:-2])
    elif req.edit_index is not None:
        msgs = conv["messages"] if conv else []
        if not 0 <= req.edit_index < len(msgs) or msgs[req.edit_index].get("role") != "user":
            raise HTTPException(status_code=400, detail="Ce message ne peut pas être modifié.")
        if not typed:
            raise HTTPException(status_code=400, detail="Le message est vide.")
        old_user = msgs[req.edit_index]
        kept = list(old_user.get("attachments") or [])
        branches = _user_branches(old_user)
        active = _active_index(old_user, "active_branch", len(branches))
        next_assistant = (
            msgs[req.edit_index + 1]
            if req.edit_index + 1 < len(msgs) and msgs[req.edit_index + 1].get("role") == "assistant"
            else None
        )
        branches[active] = {
            "content": str(old_user.get("content", "")),
            "attachments": copy.deepcopy(kept),
            "response": copy.deepcopy(next_assistant) if isinstance(next_assistant, dict) else None,
        }
        new_attachments = kept + new_files
        branches.append({"content": typed, "attachments": copy.deepcopy(new_attachments), "response": None})
        replace_messages = list(msgs[: req.edit_index])
        history_before = list(msgs[: req.edit_index])
        user_msg = {
            "role": "user",
            "content": typed,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "branches": branches,
            "active_branch": len(branches) - 1,
        }
        if new_attachments:
            user_msg["attachments"] = new_attachments
        replace_messages.append(user_msg)
    else:
        if not typed and not new_files:
            raise HTTPException(status_code=400, detail="Le message est vide.")
        if not typed:
            has_image = any(a.get("kind") == "image" for a in new_files)
            if has_image:
                typed = "Analyse l'image jointe." if len(new_files) == 1 else "Analyse les fichiers joints."
            else:
                typed = "Résume les fichiers joints."
        if not conv:
            title = typed[:42] + ("..." if len(typed) > 42 else "")
            storage.create_conversation(title)
            conversations = storage.get_conversations()
            conv = conversations[0]
        elif not conv["messages"] and conv.get("title") in ("Nouvelle discussion", "Première discussion"):
            conv["title"] = typed[:42] + ("..." if len(typed) > 42 else "")
        history_before = list(conv["messages"])
        user_msg = {"role": "user", "content": typed, "created_at": datetime.now().isoformat(timespec="seconds")}
        if new_files:
            user_msg["attachments"] = new_files
        conv["messages"].append(user_msg)
        storage.save_conversations(conversations)

    summary_text, agent_history, pending_summary = await context_summary.compact_history(
        config,
        model_cfg,
        history_before,
        conv.get("context_summary") if conv else None,
    )

    return PreparedChat(
        config=config,
        model_cfg=model_cfg,
        conv_id=conv["id"],
        title=conv.get("title", ""),
        history=agent_history,
        user_text=attachments.model_text(user_msg),
        user_images=attachments.model_images(user_msg),
        history_summary=summary_text,
        pending_summary=pending_summary,
        replace_messages=replace_messages,
        regenerate_variants=regenerate_variants,
    )


def _save_assistant_reply(prepared: PreparedChat, assistant_msg: dict[str, Any]) -> dict[str, Any] | None:
    """Append the reply to the conversation as it is on disk now.

    The file is re-read on purpose: the user may have renamed, created or deleted
    conversations while the reply was streaming; those changes must be preserved.
    Returns None if the conversation was deleted in the meantime (no resurrection).
    """
    conversations = storage.get_conversations()
    conv = next((c for c in conversations if c["id"] == prepared.conv_id), None)
    if conv is None:
        return None
    if prepared.replace_messages is not None:
        if prepared.regenerate_variants is not None:
            assistant_msg = _merge_regenerated_variants(prepared.regenerate_variants, assistant_msg)
        messages = [*copy.deepcopy(prepared.replace_messages), assistant_msg]
    else:
        messages = [*conv["messages"], assistant_msg]
    _sync_branch_response(messages)
    conv["messages"] = messages
    pending = prepared.pending_summary
    current = conv.get("context_summary")
    if pending is not None and context_summary.summary_for_messages(pending, messages):
        conv["context_summary"] = copy.deepcopy(pending)
    elif not context_summary.summary_for_messages(current, messages):
        conv.pop("context_summary", None)
    storage.save_conversations(conversations)
    return conv


def _assistant_message(
    prepared: PreparedChat,
    reply: str,
    steps: list[dict[str, Any]],
    usage: dict[str, Any] | None,
    **extra: Any,
) -> dict[str, Any]:
    msg: dict[str, Any] = {
        "role": "assistant",
        "content": reply,
        "steps": steps,
        "model_name": prepared.model_cfg.get("name", prepared.model_cfg["id"]),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        **extra,
    }
    if usage:
        msg["usage"] = usage
    return msg


def _record_usage_for_model(model_cfg: dict[str, Any], usage: dict[str, Any] | None) -> None:
    if not usage:
        return
    try:
        storage.append_usage_entry(
            {
                "ts": datetime.now().isoformat(timespec="seconds"),
                "model_id": str(model_cfg.get("id", "")),
                "model_name": str(model_cfg.get("name", "")),
                "provider": str(model_cfg.get("provider", "")),
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "calls": int(usage.get("calls") or 0),
                "elapsed_seconds": round(float(usage.get("elapsed_seconds") or 0), 1),
                "exact": bool(usage.get("exact", True)),
            }
        )
    except Exception:  # noqa: BLE001 - les statistiques ne doivent jamais casser une discussion
        log.exception("Statistiques d'usage non enregistrées")


def _record_usage(prepared: PreparedChat, usage: dict[str, Any] | None) -> None:
    _record_usage_for_model(prepared.model_cfg, usage)


def _agent_kwargs(prepared: PreparedChat, req: ChatRequest) -> dict[str, Any]:
    config, model_cfg = prepared.config, prepared.model_cfg
    return {
        "model_cfg": model_cfg,
        "history": prepared.history,
        "user_message": prepared.user_text,
        "system_prompt": _system_prompt_for_chat(config, model_cfg, prepared.user_text, req.use_agent),
        "use_agent": req.use_agent,
        "max_steps": int(config.get("max_agent_steps", 6)),
        "temperature": float(config.get("temperature", 0.7)),
        "max_history_chars": int(config.get("max_context_chars", 24000)),
        "confirm_dangerous": bool(config.get("confirm_dangerous_tools", True)),
        "plugin_permissions": dict(config.get("plugin_permissions") or {}),
        "tool_permissions": dict(config.get("tool_permissions") or {}),
        "conversation_id": prepared.conv_id,
        "user_images": prepared.user_images or [],
        "history_summary": prepared.history_summary,
    }


def _system_prompt_for_chat(config: dict[str, Any], model_cfg: dict[str, Any], text: str, use_agent: bool) -> str:
    """System prompt of the user + the long-term memory block (when memory is enabled)."""
    base = str(config.get("system_prompt", ""))
    profile = next((p for p in storage.get_profiles() if p["id"] == config.get("active_profile_id")), None)
    if profile and profile.get("prompt", "").strip():
        base = f"{base}\n\nProfil actif — {profile['name']} :\n{profile['prompt']}".strip()
    if not config.get("memory_enabled", True):
        return base
    can_remember = bool(use_agent) and any(t.name == "remember" for t in plugin_manager.get_enabled_tools())
    limit = get_context_limit(model_cfg)
    budget = 800 if limit and limit <= 4096 else memory_store.DEFAULT_BUDGET_CHARS
    block = memory_store.build_prompt_block(text, can_remember=can_remember, budget_chars=budget)
    return f"{base}\n\n{block}".strip() if block else base


# --- Pydantic Schemas ---


class ChatRequest(BaseModel):
    conversation_id: str | None = None
    message: str = ""
    model_id: str | None = None
    use_agent: bool = True
    attachment_ids: list[str] = Field(default_factory=list)
    regenerate: bool = False  # redo the last answer
    edit_index: int | None = None  # replace the user message at this index and redo everything after it
    run_id: str | None = None  # used to cancel this run from the interface


class CompareRequest(BaseModel):
    message: str = ""
    model_a_id: str | None = None
    model_b_id: str | None = None
    conversation_id: str | None = None
    use_agent: bool = False
    run_id: str | None = None


class CompareKeepPayload(BaseModel):
    conversation_id: str | None = None
    message: str = ""
    model_id: str | None = None
    model_name: str = ""
    reply: str = ""
    steps: list[dict[str, Any]] = Field(default_factory=list)
    usage: dict[str, Any] | None = None


class MessageVariantPayload(BaseModel):
    variant_index: int


class ProfilePayload(BaseModel):
    name: str
    prompt: str


class ConfirmPayload(BaseModel):
    id: str
    approved: bool
    always: bool = False


class CancelPayload(BaseModel):
    run_id: str | None = None
    conversation_id: str | None = None


class MemoryPayload(BaseModel):
    text: str


class ConversationUpdatePayload(BaseModel):
    title: str | None = None
    pinned: bool | None = None
    archived: bool | None = None


class AutoTitlePayload(BaseModel):
    model_id: str | None = None


class ModelPayload(BaseModel):
    id: str | None = None
    name: str
    provider: Literal["ollama", "openai_compatible", "local_gguf", "mock"]
    location: Literal["local", "server"] = "local"
    base_url: str = ""
    model_name: str = ""
    api_key: str = ""
    clear_api_key: bool = False
    description: str = ""


class ModelDetectPayload(BaseModel):
    id: str | None = None
    provider: Literal["ollama", "openai_compatible", "local_gguf", "mock"] = "ollama"
    base_url: str = ""
    api_key: str = ""


class ModelDownloadPayload(BaseModel):
    url: str
    filename: str = ""
    auto_register: bool = True


class ModelCompatPayload(BaseModel):
    url: str = ""
    filename: str = ""
    size_bytes: int | None = None
    local_file: str = ""


class ConfigPayload(BaseModel):
    active_model_id: str | None = None
    theme: Literal["light", "dark", "system"] | None = None
    theme_accent: Literal["teal", "blue", "amber", "violet"] | None = None
    theme_high_contrast: bool | None = None
    theme_variant: Literal["classic", "deep"] | None = None
    ui_density: Literal["comfortable", "compact"] | None = None
    system_prompt: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    agent_mode_default: bool | None = None
    max_agent_steps: int | None = Field(default=None, ge=1, le=15)
    max_context_chars: int | None = Field(default=None, ge=2000, le=400000)
    confirm_dangerous_tools: bool | None = None
    plugin_permissions: dict[str, Literal["ask", "allow", "block"]] | None = None
    tool_permissions: dict[str, Literal["ask", "allow", "block"]] | None = None
    active_profile_id: str | None = None
    memory_enabled: bool | None = None
    auto_summary_enabled: bool | None = None
    gguf_context_size: int | None = Field(default=None, ge=512, le=131072)
    gguf_gpu_layers: int | None = Field(default=None, ge=-1, le=512)
    voice_model: Literal["base", "small"] | None = None
    voice_language: Literal["fr", "en", "auto"] | None = None
    enabled_plugins: list[str] | None = None
    check_updates: bool | None = None


class TaskPayload(BaseModel):
    title: str
    prompt: str
    use_agent: bool = True


class PluginCreatePayload(BaseModel):
    id: str
    name: str
    description: str = "Plugin personnalisé"
    tool_name: str
    tool_description: str = "Outil personnalisé"


# --- Routes ---


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/state")
def api_state() -> dict[str, Any]:
    storage.ensure_dirs()
    conversations = storage.get_conversations()
    if not conversations:
        conversations = [storage.create_conversation("Première discussion")]
    return {
        "config": storage.get_config(),
        "models": [_sanitize_model(m) for m in storage.get_models()],
        "local_files": _local_model_files_info(),
        "downloads": download_manager.list_jobs(),
        "incomplete_downloads": download_manager.list_incomplete_downloads(),
        "plugins": plugin_manager.list_plugins(),
        "tasks": storage.get_tasks(),
        "conversations": _public_conversations(conversations),
        "profiles": storage.get_profiles(),
    }


@app.get("/api/update-check")
async def api_update_check() -> dict[str, Any]:
    return await update_check.check_latest_release(app.version)


@app.post("/api/chat")
async def api_chat(req: ChatRequest) -> dict[str, Any]:
    prepared = await _prepare_chat_context(req)

    try:
        result = await run_agent_chat(**_agent_kwargs(prepared, req))
    except ProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    _record_usage(prepared, result.get("usage"))
    assistant_msg = _assistant_message(prepared, result["reply"], result["steps"], result.get("usage"))
    conv = _save_assistant_reply(prepared, assistant_msg)
    if conv is None:
        raise HTTPException(status_code=404, detail="Discussion supprimée pendant la génération.")

    return {
        "conversation": _public_conversation(conv),
        "reply": result["reply"],
        "steps": result["steps"],
        "usage": result.get("usage"),
    }


async def _chat_stream_events(prepared: PreparedChat, req: ChatRequest) -> AsyncIterator[str]:
    """SSE events of /api/chat/stream; saves the partial reply if generation is interrupted."""
    run_id = (req.run_id or "").strip()[:64] or uuid.uuid4().hex
    current_task = asyncio.current_task()
    if current_task is not None:
        _ACTIVE_RUNS[run_id] = _ActiveRun(task=current_task, conversation_id=prepared.conv_id)
    try:
        yield f"data: {json.dumps({'type': 'init', 'conversation_id': prepared.conv_id, 'title': prepared.title, 'run_id': run_id}, ensure_ascii=False)}\n\n"
        partial_text = ""
        partial_steps: list[dict[str, Any]] = []
        saved = False
        try:
            async for event in run_agent_stream(**_agent_kwargs(prepared, req)):
                if event["type"] == "token":
                    partial_text += event.get("content", "")
                elif event["type"] == "step":
                    partial_steps.append(event["step"])
                if event["type"] == "done":
                    _record_usage(prepared, event.get("usage"))
                    assistant_msg = _assistant_message(prepared, event["reply"], event["steps"], event.get("usage"))
                    conv = _save_assistant_reply(prepared, assistant_msg)
                    saved = True
                    payload = {
                        "type": "done",
                        "conversation": _public_conversation(conv) if conv else None,
                        "usage": event.get("usage"),
                    }
                    yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                else:
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except (asyncio.CancelledError, GeneratorExit):
            if not saved and (partial_text or partial_steps):
                assistant_msg = _assistant_message(prepared, partial_text, partial_steps, None, interrupted=True)
                _save_assistant_reply(prepared, assistant_msg)
            raise
        except ProviderError as exc:
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)}, ensure_ascii=False)}\n\n"
        except Exception as exc:
            log.exception("Erreur interne pendant le streaming du chat")
            yield f"data: {json.dumps({'type': 'error', 'detail': f'Erreur interne : {exc}'}, ensure_ascii=False)}\n\n"
    finally:
        if current_task is not None and (_ACTIVE_RUNS.get(run_id) is None or _ACTIVE_RUNS[run_id].task is current_task):
            _ACTIVE_RUNS.pop(run_id, None)


@app.post("/api/chat/stream")
async def api_chat_stream(req: ChatRequest) -> StreamingResponse:
    prepared = await _prepare_chat_context(req)
    return StreamingResponse(
        _chat_stream_events(prepared, req),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/usage/stats")
def api_usage_stats() -> dict[str, Any]:
    return summarize_usage(storage.get_usage_entries())


@app.delete("/api/usage/stats")
def api_usage_reset() -> dict[str, Any]:
    storage.clear_usage_entries()
    return summarize_usage(storage.get_usage_entries())


@app.get("/api/memory")
def api_memory_list() -> dict[str, Any]:
    return {"items": memory_store.list_items()}


@app.post("/api/memory")
def api_memory_add(payload: MemoryPayload) -> dict[str, Any]:
    try:
        item, created = memory_store.add_item(payload.text, source="user")
    except memory_store.MemoryStoreError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"item": item, "created": created, "items": memory_store.list_items()}


@app.delete("/api/memory/{item_id}")
def api_memory_delete(item_id: str) -> dict[str, Any]:
    if not memory_store.delete_item(item_id):
        raise HTTPException(status_code=404, detail="Souvenir introuvable.")
    return {"items": memory_store.list_items()}


@app.post("/api/attachments")
async def api_upload_attachment(request: Request, name: str = "fichier") -> dict[str, Any]:
    """Upload a file (raw request body) to attach to the next message."""
    declared = int(request.headers.get("content-length") or 0)
    if declared > attachments.MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Fichier trop volumineux (20 Mo maximum).")
    raw = await request.body()
    try:
        return await asyncio.to_thread(attachments.save_upload, name, raw)
    except attachments.AttachmentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/attachments/{attachment_id}/image")
def api_attachment_image(attachment_id: str) -> FileResponse:
    found = attachments.image_file(attachment_id)
    if not found:
        raise HTTPException(status_code=404, detail="Image jointe introuvable.")
    path, mime = found
    return FileResponse(path, media_type=mime, headers={"Cache-Control": "private, max-age=3600"})


class VoiceDownloadPayload(BaseModel):
    model: str | None = None


@app.get("/api/voice/status")
def api_voice_status() -> dict[str, Any]:
    return voice.voice_status(storage.get_config())


@app.post("/api/voice/start")
def api_voice_start() -> dict[str, Any]:
    cfg = storage.get_config()
    try:
        voice.start_recording(cfg.get("voice_model"))
    except voice.VoiceError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return voice.voice_status(cfg)


@app.post("/api/voice/stop")
def api_voice_stop() -> dict[str, Any]:
    cfg = storage.get_config()
    try:
        result = voice.stop_and_transcribe(cfg.get("voice_model"), cfg.get("voice_language"))
    except voice.VoiceError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {**voice.voice_status(cfg), **result}


@app.post("/api/voice/cancel")
def api_voice_cancel() -> dict[str, Any]:
    cfg = storage.get_config()
    cancelled = voice.cancel_recording()
    return {**voice.voice_status(cfg), "cancelled": cancelled}


@app.post("/api/voice/model/download")
def api_voice_model_download(payload: VoiceDownloadPayload | None = None) -> dict[str, Any]:
    cfg = storage.get_config()
    model_key = payload.model if payload and payload.model else cfg.get("voice_model")
    try:
        voice.start_model_download(model_key)
    except voice.VoiceError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return voice.voice_status(cfg)


@app.post("/api/profiles")
def api_add_profile(payload: ProfilePayload) -> dict[str, Any]:
    name = re.sub(r"\s+", " ", payload.name).strip()[:40]
    prompt = payload.prompt.strip()[:4000]
    if not name or not prompt:
        raise HTTPException(status_code=400, detail="Le nom et les instructions du profil sont obligatoires.")
    cfg = storage.get_config()
    custom = list(cfg.get("custom_profiles") or [])
    custom.append({"id": uuid.uuid4().hex[:8], "name": name, "prompt": prompt})
    cfg["custom_profiles"] = custom
    storage.save_config(cfg)
    return {"profiles": storage.get_profiles(), "config": storage.get_config()}


@app.delete("/api/profiles/{profile_id}")
def api_delete_profile(profile_id: str) -> dict[str, Any]:
    cfg = storage.get_config()
    custom = list(cfg.get("custom_profiles") or [])
    kept = [p for p in custom if p.get("id") != profile_id]
    if len(kept) == len(custom):
        raise HTTPException(status_code=404, detail="Profil introuvable (les profils fournis ne sont pas supprimables).")
    cfg["custom_profiles"] = kept
    if cfg.get("active_profile_id") == profile_id:
        cfg["active_profile_id"] = "default"
    storage.save_config(cfg)
    return {"profiles": storage.get_profiles(), "config": storage.get_config()}


@app.post("/api/chat/confirm")
async def api_chat_confirm(payload: ConfirmPayload) -> dict[str, Any]:
    """Answer to a "confirm" event: allow or refuse a sensitive tool call."""
    if not broker.resolve(payload.id, payload.approved, payload.always):
        raise HTTPException(status_code=404, detail="Demande de confirmation expirée ou introuvable.")
    return {"ok": True}


@app.post("/api/chat/cancel")
async def api_chat_cancel(payload: CancelPayload) -> dict[str, Any]:
    """Cancel a running streamed generation (and any pending confirmation of that run)."""
    if not payload.run_id and not payload.conversation_id:
        raise HTTPException(status_code=400, detail="Identifiant de tâche manquant.")
    cancelled = _cancel_active_runs(run_id=payload.run_id, conversation_id=payload.conversation_id)
    return {"cancelled": len(cancelled), "run_ids": cancelled}


def _pick_compare_model(models: list[dict[str, Any]], model_id: str | None, fallback_active: str | None = None):
    target = model_id or fallback_active
    if target:
        return next((m for m in models if m.get("id") == target), None)
    return None


async def _compare_stream_events(
    config: dict[str, Any],
    model_a: dict[str, Any],
    model_b: dict[str, Any],
    history: list[dict[str, Any]],
    req: CompareRequest,
    conversation_id: str | None,
    history_summary: str = "",
) -> AsyncIterator[str]:
    run_id = (req.run_id or "").strip()[:64] or uuid.uuid4().hex
    current_task = asyncio.current_task()
    if current_task is not None:
        _ACTIVE_RUNS[run_id] = _ActiveRun(task=current_task, conversation_id=conversation_id)
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    async def run_slot(slot: str, model_cfg: dict[str, Any]) -> None:
        kwargs = {
            "model_cfg": model_cfg,
            "history": copy.deepcopy(history),
            "user_message": req.message.strip(),
            "system_prompt": _system_prompt_for_chat(config, model_cfg, req.message.strip(), req.use_agent),
            "use_agent": req.use_agent,
            "max_steps": int(config.get("max_agent_steps", 6)),
            "temperature": float(config.get("temperature", 0.7)),
            "max_history_chars": int(config.get("max_context_chars", 24000)),
            "confirm_dangerous": bool(config.get("confirm_dangerous_tools", True)),
            "plugin_permissions": dict(config.get("plugin_permissions") or {}),
            "tool_permissions": dict(config.get("tool_permissions") or {}),
            "conversation_id": None,
            "history_summary": history_summary,
        }
        try:
            async for event in run_agent_stream(**kwargs):
                kind = event.get("type")
                if kind == "token":
                    await queue.put({"type": "token", "slot": slot, "content": event.get("content", "")})
                elif kind in ("step_start", "step", "confirm"):
                    forwarded = dict(event)
                    forwarded["slot"] = slot
                    await queue.put(forwarded)
                elif kind == "done":
                    _record_usage_for_model(model_cfg, event.get("usage"))
                    await queue.put(
                        {
                            "type": "done",
                            "slot": slot,
                            "content": event.get("reply", ""),
                            "steps": event.get("steps", []),
                            "usage": event.get("usage"),
                            "model_id": model_cfg.get("id", ""),
                            "model_name": model_cfg.get("name", model_cfg.get("id", "")),
                        }
                    )
        except asyncio.CancelledError:
            raise
        except ProviderError as exc:
            await queue.put({"type": "error", "slot": slot, "detail": str(exc)})
        except Exception as exc:  # noqa: BLE001 - une erreur d'un modèle ne doit pas couper l'autre
            log.exception("Erreur interne du comparateur (%s)", slot)
            await queue.put({"type": "error", "slot": slot, "detail": f"Erreur interne : {exc}"})
        finally:
            with contextlib.suppress(Exception):
                await queue.put({"type": "slot_end", "slot": slot})

    tasks = [
        asyncio.create_task(run_slot("a", model_a)),
        asyncio.create_task(run_slot("b", model_b)),
    ]
    try:
        init_payload = {
            "type": "init",
            "run_id": run_id,
            "models": {
                "a": {"id": model_a["id"], "name": model_a.get("name", model_a["id"])},
                "b": {"id": model_b["id"], "name": model_b.get("name", model_b["id"])},
            },
        }
        yield f"data: {json.dumps(init_payload, ensure_ascii=False)}\n\n"
        ended: set[str] = set()
        while len(ended) < 2:
            event = await queue.get()
            if event["type"] == "slot_end":
                ended.add(event["slot"])
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        yield f"data: {json.dumps({'type': 'finished', 'run_id': run_id}, ensure_ascii=False)}\n\n"
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        with contextlib.suppress(BaseException):
            await asyncio.gather(*tasks, return_exceptions=True)
        if current_task is not None and (_ACTIVE_RUNS.get(run_id) is None or _ACTIVE_RUNS[run_id].task is current_task):
            _ACTIVE_RUNS.pop(run_id, None)


@app.post("/api/compare/stream")
async def api_compare_stream(req: CompareRequest) -> StreamingResponse:
    message = req.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Le message est vide.")
    config = storage.get_config()
    models = storage.get_models()
    model_a = _pick_compare_model(models, req.model_a_id, config.get("active_model_id"))
    if not model_a:
        raise HTTPException(status_code=404, detail="Premier modèle introuvable.")
    model_b = _pick_compare_model(models, req.model_b_id)
    if req.model_b_id and not model_b:
        raise HTTPException(status_code=404, detail="Second modèle introuvable.")
    if not req.model_b_id:
        model_b = next((m for m in models if m.get("id") != model_a.get("id")), None)
        if not model_b:
            raise HTTPException(status_code=400, detail="Ajoutez un second modèle pour lancer une comparaison.")
    if model_b.get("id") == model_a.get("id"):
        raise HTTPException(status_code=400, detail="Choisissez deux modèles différents pour la comparaison.")
    await refresh_context_limit(model_a)
    await refresh_context_limit(model_b)
    conversation = None
    if req.conversation_id:
        conversation = next((c for c in storage.get_conversations() if c["id"] == req.conversation_id), None)
        if conversation is None:
            raise HTTPException(status_code=404, detail="Discussion introuvable.")
    history = list(conversation.get("messages") or []) if conversation else []
    history_summary = ""
    if conversation and config.get("auto_summary_enabled", True):
        valid = context_summary.valid_summary(conversation)
        if valid:
            history_summary = valid["text"]
            history = history[valid["covered"]:]
    req = req.model_copy(update={"message": message})
    return StreamingResponse(
        _compare_stream_events(
            config, model_a, model_b, history, req, req.conversation_id, history_summary=history_summary
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/compare/keep")
def api_compare_keep(payload: CompareKeepPayload) -> dict[str, Any]:
    message = payload.message.strip()
    reply = str(payload.reply or "")
    if not message:
        raise HTTPException(status_code=400, detail="Le message est vide.")
    if not reply.strip():
        raise HTTPException(status_code=400, detail="La réponse à conserver est vide.")
    conversations = storage.get_conversations()
    conv = None
    if payload.conversation_id:
        conv = next((c for c in conversations if c["id"] == payload.conversation_id), None)
    if conv is None:
        title = message[:42] + ("..." if len(message) > 42 else "")
        storage.create_conversation(title)
        conversations = storage.get_conversations()
        conv = conversations[0]
    elif not conv["messages"] and conv.get("title") in ("Nouvelle discussion", "Première discussion"):
        conv["title"] = message[:42] + ("..." if len(message) > 42 else "")
    model_cfg = next((m for m in storage.get_models() if payload.model_id and m.get("id") == payload.model_id), None)
    model_name = (
        payload.model_name.strip()
        or (model_cfg.get("name") if model_cfg else "")
        or (payload.model_id or "Assistant")
    )
    conv["messages"].append(
        {"role": "user", "content": message, "created_at": datetime.now().isoformat(timespec="seconds")}
    )
    assistant_msg: dict[str, Any] = {
        "role": "assistant",
        "content": reply,
        "steps": copy.deepcopy(payload.steps or []),
        "model_name": model_name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    if payload.usage:
        assistant_msg["usage"] = copy.deepcopy(payload.usage)
    conv["messages"].append(assistant_msg)
    storage.save_conversations(conversations)
    return {"conversation": _public_conversation(conv), "conversations": _public_conversations(conversations)}


@app.get("/api/journal")
def api_journal_list() -> dict[str, Any]:
    return {"entries": journal.list_entries(), "max_entries": journal.MAX_ENTRIES}


@app.delete("/api/journal")
def api_journal_clear() -> dict[str, Any]:
    journal.clear_entries()
    return {"entries": []}


@app.post("/api/journal/{entry_id}/undo")
async def api_journal_undo(entry_id: str) -> dict[str, Any]:
    entry = journal.find_entry(entry_id, include_private=True)
    if entry is None:
        raise HTTPException(status_code=404, detail="Action introuvable dans le journal.")
    if entry.get("undone"):
        raise HTTPException(status_code=409, detail="Cette action a déjà été annulée.")
    if not entry.get("undoable") or "_snapshot" not in entry:
        raise HTTPException(status_code=400, detail="Cette action ne peut pas être annulée.")
    result = await plugin_manager.undo_tool_async(str(entry.get("tool") or ""), entry.get("_snapshot"))
    if result.strip().lower().startswith("erreur"):
        raise HTTPException(status_code=400, detail=result)
    updated = journal.mark_undone(entry_id, result)
    return {"entry": updated, "entries": journal.list_entries(), "result": result}


@app.post("/api/conversations")
def api_new_conversation() -> dict[str, Any]:
    conv = storage.create_conversation("Nouvelle discussion")
    return {"conversation": conv, "conversations": _public_conversations(storage.get_conversations())}


def _export_message_models(conv: dict[str, Any]) -> list[str]:
    names: list[str] = []
    for msg in conv.get("messages") or []:
        if msg.get("role") != "assistant":
            continue
        name = str(msg.get("model_name") or "").strip()
        if name and name not in names:
            names.append(name)
    return names


def _export_usage_text(usage: Any) -> str:
    if not isinstance(usage, dict):
        return ""
    parts = [f"{key}={value}" for key, value in usage.items() if isinstance(value, (int, float))]
    return ", ".join(parts)


def _export_markdown(conv: dict[str, Any], exported_at: str) -> str:
    messages = conv.get("messages") or []
    lines = [f"# {conv.get('title', 'Discussion')}", "", f"- **Créée le** : {conv.get('created_at', '?')}"]
    lines.append(f"- **Exportée le** : {exported_at}")
    lines.append(f"- **Messages** : {len(messages)}")
    models = _export_message_models(conv)
    if models:
        lines.append(f"- **Modèles utilisés** : {', '.join(models)}")
    flags = []
    if conv.get("pinned"):
        flags.append("épinglée")
    if conv.get("archived"):
        flags.append("archivée")
    if flags:
        lines.append(f"- **Statut** : {', '.join(flags)}")
    lines += ["", "---", ""]
    for msg in messages:
        who = "Vous" if msg.get("role") == "user" else f"Assistant ({msg.get('model_name', 'modèle')})"
        lines.append(f"## {who}")
        lines.append("")
        stamp = msg.get("created_at")
        if stamp:
            lines.append(f"*{stamp}*")
            lines.append("")
        lines.append(str(msg.get("content", "")))
        for att in msg.get("attachments") or []:
            label = "Image jointe" if att.get("kind") == "image" else "Pièce jointe"
            lines.append("")
            lines.append(f"> {label} : {att.get('name', 'fichier')}")
        usage_text = _export_usage_text(msg.get("usage"))
        if usage_text:
            lines += ["", f"> Consommation : {usage_text}"]
        for att in msg.get("attachments") or []:
            if att.get("kind") == "image" and att.get("id"):
                lines += ["", f"![{att.get('name', 'image')}](/api/attachments/{att.get('id')}/image)"]
        steps = msg.get("steps") or []
        if steps:
            lines += ["", "<details>", f"<summary>Actions de l'agent ({len(steps)})</summary>", ""]
            for number, step in enumerate(steps, 1):
                status = step.get("status", "")
                lines.append(f"{number}. **{step.get('tool', 'outil')}** ({status})")
                args = step.get("arguments")
                if args:
                    lines.append(f"   - Arguments : `{json.dumps(args, ensure_ascii=False)}`")
                result = str(step.get("result", "")).replace("\r\n", "\n").replace("\n", " ")
                lines.append(f"   - Résultat : {result[:1200]}")
            lines += ["", "</details>"]
        branches = msg.get("branches") if msg.get("role") == "user" else None
        if isinstance(branches, list) and len(branches) > 1:
            active = _active_index(msg, "active_branch", len(branches))
            lines += ["", "<details>", f"<summary>Autres branches ({len(branches) - 1})</summary>", ""]
            for index, branch in enumerate(branches):
                if index == active or not isinstance(branch, dict):
                    continue
                lines.append(f"### Branche {index + 1}")
                lines.append("")
                lines.append(str(branch.get("content", "")))
                for att in branch.get("attachments") or []:
                    lines.append("")
                    lines.append(f"> Pièce jointe : {att.get('name', 'fichier')}")
                response = branch.get("response")
                if isinstance(response, dict):
                    lines += ["", f"**Réponse ({response.get('model_name', 'modèle')})** :", ""]
                    lines.append(str(response.get("content", "")))
                lines.append("")
            lines += ["</details>"]
        variants = msg.get("variants") if msg.get("role") == "assistant" else None
        if isinstance(variants, list) and len(variants) > 1:
            active_variant = _active_index(msg, "active_variant", len(variants))
            lines += ["", "<details>", f"<summary>Autres variantes ({len(variants) - 1})</summary>", ""]
            for index, variant in enumerate(variants):
                if index == active_variant or not isinstance(variant, dict):
                    continue
                lines.append(f"### Variante {index + 1} — {variant.get('model_name', 'modèle')}")
                lines.append("")
                lines.append(str(variant.get("content", "")))
                lines.append("")
            lines += ["</details>"]
        lines.append("")
    return "\n".join(lines)


def _html_export_content(text: Any) -> str:
    return html.escape(str(text or ""), quote=True)


def _html_export_attachments(attachments_list: list[dict[str, Any]]) -> str:
    if not attachments_list:
        return ""
    items = []
    for att in attachments_list:
        label = "Image" if att.get("kind") == "image" else "Fichier"
        items.append(f"<li>{label} : {_html_export_content(att.get('name', 'fichier'))}</li>")
    return "<ul class=\"attachments\">" + "".join(items) + "</ul>"


def _html_export_steps(steps: list[dict[str, Any]]) -> str:
    if not steps:
        return ""
    blocks = []
    for number, step in enumerate(steps, 1):
        title = f"{number}. {_html_export_content(step.get('tool', 'outil'))}"
        status = _html_export_content(step.get("status", ""))
        args = step.get("arguments")
        args_html = ""
        if args:
            args_html = (
                "<div class=\"tool-args\"><strong>Arguments</strong><pre>"
                + html.escape(json.dumps(args, ensure_ascii=False, indent=2), quote=True)
                + "</pre></div>"
            )
        result = (
            "<div class=\"tool-result\"><strong>Résultat</strong><pre>"
            + _html_export_content(step.get("result", ""))
            + "</pre></div>"
        )
        blocks.append(f"<li><details><summary>{title} <span class=\"status\">{status}</span></summary>{args_html}{result}</details></li>")
    return (
        "<details class=\"steps\"><summary>Actions de l'agent (" + str(len(steps)) + ")</summary><ol>"
        + "".join(blocks)
        + "</ol></details>"
    )


def _html_export_alternatives(msg: dict[str, Any]) -> str:
    if msg.get("role") == "assistant":
        variants = msg.get("variants")
        if not isinstance(variants, list) or len(variants) <= 1:
            return ""
        active = _active_index(msg, "active_variant", len(variants))
        blocks = []
        for index, variant in enumerate(variants):
            if index == active or not isinstance(variant, dict):
                continue
            blocks.append(
                f"<section class=\"alt\"><h4>Variante {index + 1} — "
                f"{_html_export_content(variant.get('model_name', 'modèle'))}</h4>"
                f"<div class=\"msg-content\">{_html_export_content(variant.get('content', ''))}</div></section>"
            )
        if not blocks:
            return ""
        return (
            "<details class=\"alternatives\"><summary>Autres variantes ("
            + str(len(blocks))
            + ")</summary>"
            + "".join(blocks)
            + "</details>"
        )
    branches = msg.get("branches")
    if not isinstance(branches, list) or len(branches) <= 1:
        return ""
    active = _active_index(msg, "active_branch", len(branches))
    blocks = []
    for index, branch in enumerate(branches):
        if index == active or not isinstance(branch, dict):
            continue
        response = branch.get("response")
        response_html = ""
        if isinstance(response, dict):
            response_html = (
                f"<h5>Réponse ({_html_export_content(response.get('model_name', 'modèle'))})</h5>"
                f"<div class=\"msg-content\">{_html_export_content(response.get('content', ''))}</div>"
            )
        blocks.append(
            f"<section class=\"alt\"><h4>Branche {index + 1}</h4>"
            f"<div class=\"msg-content\">{_html_export_content(branch.get('content', ''))}</div>"
            + _html_export_attachments(list(branch.get("attachments") or []))
            + response_html
            + "</section>"
        )
    if not blocks:
        return ""
    return (
        "<details class=\"alternatives\"><summary>Autres branches ("
        + str(len(blocks))
        + ")</summary>"
        + "".join(blocks)
        + "</details>"
    )


def _html_export_document(conv: dict[str, Any], exported_at: str, auto_print: bool) -> str:
    messages = conv.get("messages") or []
    title = str(conv.get("title", "Discussion"))
    meta_items = [
        f"<span>Créée le {_html_export_content(conv.get('created_at', '?'))}</span>",
        f"<span>Exportée le {_html_export_content(exported_at)}</span>",
        f"<span>{len(messages)} message(s)</span>",
    ]
    models = _export_message_models(conv)
    if models:
        meta_items.append(f"<span>Modèles : {_html_export_content(', '.join(models))}</span>")
    if conv.get("pinned"):
        meta_items.append("<span>Épinglée</span>")
    if conv.get("archived"):
        meta_items.append("<span>Archivée</span>")
    rendered_messages = []
    for msg in messages:
        is_user = msg.get("role") == "user"
        role_class = "user" if is_user else "assistant"
        role_label = "Vous" if is_user else f"Assistant — {msg.get('model_name', 'modèle')}"
        stamp = msg.get("created_at")
        time_html = f"<time>{_html_export_content(stamp)}</time>" if stamp else ""
        usage_text = _export_usage_text(msg.get("usage"))
        usage_html = f"<span class=\"usage\">Consommation : {_html_export_content(usage_text)}</span>" if usage_text else ""
        rendered_messages.append(
            f"<article class=\"message {role_class}\">"
            f"<header><strong>{_html_export_content(role_label)}</strong>{time_html}{usage_html}</header>"
            f"<div class=\"msg-content\">{_html_export_content(msg.get('content', ''))}</div>"
            + _html_export_attachments(list(msg.get("attachments") or []))
            + _html_export_steps(list(msg.get("steps") or []))
            + _html_export_alternatives(msg)
            + "</article>"
        )
    print_script = (
        "<script>window.addEventListener('load', function () { setTimeout(function () { window.print(); }, 250); });</script>"
        if auto_print
        else ""
    )
    return f"""<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_html_export_content(title)}</title>
<style>
  :root {{ color-scheme: light; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 28px 20px 48px; background: #f3f5f7; color: #1f2937;
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif; line-height: 1.6; }}
  .page {{ max-width: 860px; margin: 0 auto; background: #fff; border: 1px solid #e2e8f0;
    border-radius: 14px; padding: 30px 34px; box-shadow: 0 8px 24px rgba(15, 23, 42, .06); }}
  .toolbar {{ max-width: 860px; margin: 0 auto 14px; display: flex; justify-content: flex-end; }}
  .toolbar button {{ border: 0; border-radius: 9px; padding: 10px 16px; background: #0f766e; color: #fff;
    font: inherit; font-weight: 600; cursor: pointer; }}
  .toolbar button:hover {{ background: #115e59; }}
  h1 {{ margin: 0 0 10px; font-size: 1.65rem; line-height: 1.25; }}
  .meta {{ display: flex; flex-wrap: wrap; gap: 6px 14px; color: #64748b; font-size: .86rem;
    padding-bottom: 16px; border-bottom: 1px solid #e2e8f0; }}
  .message {{ margin-top: 20px; padding: 14px 16px; border-radius: 12px; border: 1px solid #e2e8f0; }}
  .message.user {{ background: #f0fdfa; border-color: #99f6e4; }}
  .message.assistant {{ background: #fff; }}
  .message header {{ display: flex; flex-wrap: wrap; align-items: baseline; gap: 8px 12px; margin-bottom: 8px; }}
  .message header strong {{ font-size: .95rem; }}
  .message time, .message .usage {{ color: #64748b; font-size: .78rem; }}
  .msg-content {{ white-space: pre-wrap; overflow-wrap: anywhere; }}
  .attachments {{ margin: 10px 0 0; padding-left: 20px; color: #475569; font-size: .88rem; }}
  details {{ margin-top: 12px; border: 1px solid #e2e8f0; border-radius: 9px; padding: 8px 12px;
    background: #f8fafc; font-size: .9rem; }}
  summary {{ cursor: pointer; font-weight: 600; }}
  ol {{ padding-left: 20px; }}
  .status {{ color: #64748b; font-weight: 400; font-size: .8rem; }}
  pre {{ margin: 4px 0 8px; padding: 8px 10px; background: #fff; border: 1px solid #e2e8f0;
    border-radius: 6px; white-space: pre-wrap; overflow-wrap: anywhere; font-size: .82rem; }}
  .alt {{ margin-top: 10px; padding: 10px; border-left: 3px solid #94a3b8; background: #fff; }}
  .alt h4 {{ margin: 0 0 6px; font-size: .9rem; }}
  .alt h5 {{ margin: 10px 0 4px; font-size: .85rem; }}
  @media print {{
    body {{ background: #fff; padding: 0; }}
    .page {{ border: 0; box-shadow: none; border-radius: 0; padding: 0; max-width: none; }}
    .toolbar {{ display: none; }}
    .message, details {{ break-inside: avoid; }}
  }}
</style>
</head>
<body>
<div class="toolbar"><button type="button" onclick="window.print()">Imprimer / Enregistrer en PDF</button></div>
<main class="page">
<h1>{_html_export_content(title)}</h1>
<div class="meta">{''.join(meta_items)}</div>
{''.join(rendered_messages)}
</main>
{print_script}
</body>
</html>
"""


@app.get("/api/conversations/{conv_id}/export")
def api_export_conversation(
    conv_id: str, request: Request, format: Literal["md", "json", "html"] = "md", inline: bool = False
):
    conv = next((c for c in storage.get_conversations() if c["id"] == conv_id), None)
    if not conv:
        raise HTTPException(status_code=404, detail="Discussion introuvable.")
    slug = re.sub(r"[^a-z0-9]+", "-", str(conv.get("title", "discussion")).lower()).strip("-")[:40] or "discussion"
    filename = f"{slug}-{conv['id']}.{format}"
    headers = {"Content-Disposition": f'attachment; filename="{filename}"'}
    exported_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    if format == "json":
        return JSONResponse(conv, headers=headers)
    if format == "html":
        auto_print = request.query_params.get("print") in {"1", "true", "yes"}
        document = _html_export_document(conv, exported_at, auto_print)
        if inline:
            return HTMLResponse(document, headers={"Cache-Control": "no-store"})
        return HTMLResponse(document, headers=headers)

    return PlainTextResponse(
        _export_markdown(conv, exported_at),
        media_type="text/markdown; charset=utf-8",
        headers=headers,
    )


@app.patch("/api/conversations/{conv_id}")
def api_update_conversation(conv_id: str, payload: ConversationUpdatePayload) -> dict[str, Any]:
    if payload.title is None and payload.pinned is None and payload.archived is None:
        raise HTTPException(status_code=400, detail="Aucune modification demandée.")
    conversations = storage.get_conversations()
    conv = next((c for c in conversations if c["id"] == conv_id), None)
    if not conv:
        raise HTTPException(status_code=404, detail="Discussion introuvable.")
    if payload.title is not None:
        title = payload.title.strip()
        if not title:
            raise HTTPException(status_code=400, detail="Le titre ne peut pas être vide.")
        conv["title"] = title[:80]
    if payload.pinned is not None:
        conv["pinned"] = bool(payload.pinned)
    if payload.archived is not None:
        conv["archived"] = bool(payload.archived)
    storage.save_conversations(conversations)
    return {"conversation": _public_conversation(conv), "conversations": _public_conversations(conversations)}


@app.patch("/api/conversations/{conv_id}/messages/{message_index}/variant")
def api_switch_message_variant(
    conv_id: str, message_index: int, payload: MessageVariantPayload
) -> dict[str, Any]:
    conversations = storage.get_conversations()
    conv = next((c for c in conversations if c["id"] == conv_id), None)
    if not conv:
        raise HTTPException(status_code=404, detail="Discussion introuvable.")
    msgs = list(conv.get("messages") or [])
    if not 0 <= message_index < len(msgs):
        raise HTTPException(status_code=404, detail="Message introuvable.")
    msg = msgs[message_index]
    role = msg.get("role")
    if role == "assistant":
        variants = _assistant_variants(msg)
        if not 0 <= payload.variant_index < len(variants):
            raise HTTPException(status_code=400, detail="Variante introuvable.")
        updated = _apply_assistant_variant(msg, variants[payload.variant_index])
        updated["variants"] = variants
        updated["active_variant"] = payload.variant_index
        msgs[message_index] = updated
        if message_index > 0 and msgs[message_index - 1].get("role") == "user":
            prev = dict(msgs[message_index - 1])
            if isinstance(prev.get("branches"), list) and prev["branches"]:
                branches = _user_branches(prev)
                active = _active_index(prev, "active_branch", len(branches))
                branches[active] = {
                    **branches[active],
                    "content": str(prev.get("content", "")),
                    "attachments": copy.deepcopy(list(prev.get("attachments") or [])),
                    "response": copy.deepcopy(updated),
                }
                prev["branches"] = branches
                prev["active_branch"] = active
                msgs[message_index - 1] = prev
        conv["messages"] = msgs
    elif role == "user":
        branches = _user_branches(msg)
        current = _active_index(msg, "active_branch", len(branches))
        following = (
            msgs[message_index + 1]
            if message_index + 1 < len(msgs) and msgs[message_index + 1].get("role") == "assistant"
            else None
        )
        branches[current] = {
            "content": str(msg.get("content", "")),
            "attachments": copy.deepcopy(list(msg.get("attachments") or [])),
            "response": copy.deepcopy(following) if isinstance(following, dict) else None,
        }
        if not 0 <= payload.variant_index < len(branches):
            raise HTTPException(status_code=400, detail="Branche introuvable.")
        chosen = branches[payload.variant_index]
        updated_user = dict(msg)
        updated_user["content"] = str(chosen.get("content", ""))
        attachments_copy = copy.deepcopy(list(chosen.get("attachments") or []))
        if attachments_copy:
            updated_user["attachments"] = attachments_copy
        else:
            updated_user.pop("attachments", None)
        updated_user["branches"] = branches
        updated_user["active_branch"] = payload.variant_index
        response = chosen.get("response") if isinstance(chosen.get("response"), dict) else None
        new_messages = [*msgs[:message_index], updated_user]
        if response is not None:
            new_messages.append(copy.deepcopy(response))
        conv["messages"] = new_messages
    else:
        raise HTTPException(status_code=400, detail="Ce message ne peut pas être modifié.")
    if not context_summary.summary_for_messages(conv.get("context_summary"), conv["messages"]):
        conv.pop("context_summary", None)
    storage.save_conversations(conversations)
    return {"conversation": _public_conversation(conv), "conversations": _public_conversations(conversations)}


def _is_auto_title(title: str, first_user_text: str) -> bool:
    typed = first_user_text.strip()
    auto = typed[:42] + ("..." if len(typed) > 42 else "")
    return title in ("", "Nouvelle discussion", "Première discussion") or title == auto


def _clean_generated_title(raw: str) -> str:
    line = next((ln.strip() for ln in str(raw or "").splitlines() if ln.strip()), "")
    line = re.sub(r"^(?:titre|title)\s*:\s*", "", line, flags=re.IGNORECASE)
    line = line.strip(" \t\"'«»“”`*_#").rstrip(" .*_#").strip()
    if len(line) > 60:
        line = line[:57].rstrip() + "..."
    return line


@app.post("/api/conversations/{conv_id}/auto-title")
async def api_auto_title_conversation(conv_id: str, payload: AutoTitlePayload) -> dict[str, Any]:
    conv = next((c for c in storage.get_conversations() if c["id"] == conv_id), None)
    if not conv:
        raise HTTPException(status_code=404, detail="Discussion introuvable.")
    first_user = next((m for m in conv.get("messages") or [] if m.get("role") == "user"), None)
    if first_user is None:
        raise HTTPException(status_code=400, detail="Cette discussion n'a pas encore de message à titrer.")
    current_title = str(conv.get("title") or "")
    first_text = str(first_user.get("content") or "").strip()
    if not _is_auto_title(current_title, first_text):
        return {"title": current_title, "changed": False}

    config = storage.get_config()
    models = storage.get_models()
    target_model_id = payload.model_id or config.get("active_model_id")
    model_cfg = next((m for m in models if m["id"] == target_model_id), None)
    if not model_cfg:
        raise HTTPException(status_code=404, detail="Modèle sélectionné introuvable.")
    if model_cfg.get("provider") == "mock":
        return {"title": current_title, "changed": False}

    title_messages = [
        {
            "role": "system",
            "content": (
                "Tu génères le titre d'une discussion à partir du premier message de l'utilisateur. "
                "Réponds uniquement par le titre : 2 à 6 mots, dans la langue du message, "
                "sans guillemets, sans point final et sans préfixe."
            ),
        },
        {"role": "user", "content": first_text[:2000]},
    ]
    try:
        raw = await chat_with_model(model_cfg, title_messages, temperature=0.2)
    except ProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    new_title = _clean_generated_title(raw)

    conversations = storage.get_conversations()
    conv = next((c for c in conversations if c["id"] == conv_id), None)
    if not conv:
        raise HTTPException(status_code=404, detail="Discussion introuvable.")
    if not new_title or not _is_auto_title(str(conv.get("title") or ""), first_text):
        return {"title": conv.get("title", ""), "changed": False}
    conv["title"] = new_title
    storage.save_conversations(conversations)
    return {"title": new_title, "changed": True}


@app.delete("/api/conversations/{conv_id}")
def api_delete_conversation(conv_id: str) -> dict[str, Any]:
    conversations = [c for c in storage.get_conversations() if c["id"] != conv_id]
    if not conversations:
        conversations = [storage.create_conversation("Nouvelle discussion")]
    else:
        storage.save_conversations(conversations)
    return {"conversations": _public_conversations(conversations)}


@app.post("/api/models")
def api_save_model(payload: ModelPayload) -> dict[str, Any]:
    models = storage.get_models()
    model_id = payload.id or f"{payload.provider}-{str(uuid.uuid4())[:6]}"
    existing = next((m for m in models if m["id"] == model_id), None)

    api_key = payload.api_key.strip()
    if not api_key and existing and not payload.clear_api_key:
        api_key = str(existing.get("api_key") or "")

    entry = {
        "id": model_id,
        "name": payload.name.strip(),
        "provider": payload.provider,
        "location": payload.location,
        "base_url": payload.base_url.strip(),
        "model_name": payload.model_name.strip(),
        "api_key": api_key,
        "description": payload.description.strip(),
    }

    idx = next((i for i, m in enumerate(models) if m["id"] == model_id), None)
    if idx is not None:
        models[idx] = entry
    else:
        models.append(entry)

    storage.save_models(models)
    return {"model": _sanitize_model(entry), "models": [_sanitize_model(m) for m in models]}


@app.delete("/api/models/{model_id}")
def api_delete_model(model_id: str) -> dict[str, Any]:
    models = storage.get_models()
    if len(models) <= 1:
        raise HTTPException(status_code=400, detail="Vous devez conserver au moins un modèle.")
    models = [m for m in models if m["id"] != model_id]
    storage.save_models(models)

    cfg = storage.get_config()
    if cfg.get("active_model_id") == model_id:
        cfg["active_model_id"] = models[0]["id"]
        storage.save_config(cfg)

    return {"models": [_sanitize_model(m) for m in models], "config": cfg}


@app.post("/api/models/test")
async def api_test_model(payload: ModelPayload) -> dict[str, Any]:
    data = payload.model_dump()
    if not data.get("api_key") and payload.id:
        existing = next((m for m in storage.get_models() if m["id"] == payload.id), None)
        if existing:
            data["api_key"] = existing.get("api_key", "")
    return await test_connection(data)


@app.get("/api/ollama/models")
async def api_ollama_models(base_url: str = "") -> dict[str, Any]:
    try:
        models = await list_ollama_models(base_url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    if models:
        message = f"{len(models)} modèle(s) Ollama détecté(s)."
    else:
        message = "Aucun modèle installé dans Ollama (ex: ollama pull llama3.2)."
    return {"ok": True, "models": models, "message": message}


@app.post("/api/models/detect")
async def api_detect_models(payload: ModelDetectPayload) -> dict[str, Any]:
    data = payload.model_dump()
    if not data.get("api_key") and payload.id:
        existing = next((m for m in storage.get_models() if m["id"] == payload.id), None)
        if existing:
            data["api_key"] = existing.get("api_key", "")
    provider = data["provider"]
    try:
        if provider == "ollama":
            models = await list_ollama_models(data.get("base_url") or "")
        elif provider == "openai_compatible":
            models = await list_openai_models(data.get("base_url") or "", data.get("api_key") or "")
        elif provider == "mock":
            models = [
                {
                    "name": "demo-assistant",
                    "size_bytes": None,
                    "parameter_size": "",
                    "quantization": "",
                    "owner": "Mode Démo",
                }
            ]
        else:
            raise ValueError(
                "Détection indisponible pour un fichier GGUF local : choisissez directement un fichier dans « Modèles locaux »."
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    if models:
        message = f"{len(models)} modèle(s) détecté(s)."
    elif provider == "ollama":
        message = "Aucun modèle installé dans Ollama (ex: ollama pull llama3.2)."
    else:
        message = "Aucun modèle listé par le serveur (vérifiez l'URL, la clé API et que le serveur est lancé)."
    return {"ok": True, "provider": provider, "models": models, "message": message}


@app.get("/api/models/search-hf")
async def api_search_hf(query: str = "") -> dict[str, Any]:
    try:
        results = await search_huggingface_models(query)
        return {"results": results}
    except DownloadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Erreur lors de la recherche Hugging Face : {exc}") from exc


@app.get("/api/models/inspect")
async def api_inspect_model_source(url: str = "") -> dict[str, Any]:
    try:
        result = await inspect_model_source(url)
    except DownloadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Impossible d'inspecter la source : {exc}") from exc
    system = model_compat.get_system_info()
    for file in result.get("files") or []:
        file["quick_compat"] = model_compat.assess_compatibility(
            filename=str(file.get("name") or ""),
            size_bytes=file.get("size_bytes"),
            system=system,
        )
    result["system"] = system
    return result


@app.get("/api/system/info")
def api_system_info() -> dict[str, Any]:
    return model_compat.get_system_info()


@app.post("/api/models/compat")
async def api_model_compat(payload: ModelCompatPayload) -> dict[str, Any]:
    try:
        if payload.local_file:
            return await model_compat.check_local_file_compat(payload.local_file)
        if payload.url.strip():
            return await model_compat.check_url_compat(
                payload.url, filename=payload.filename or None, size_bytes=payload.size_bytes
            )
    except DownloadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    raise HTTPException(status_code=400, detail="Indiquez l'URL d'un fichier .gguf ou un fichier local de models_locaux/.")


@app.post("/api/models/download")
async def api_start_model_download(payload: ModelDownloadPayload) -> dict[str, Any]:
    try:
        job = download_manager.start_download(
            raw_url=payload.url,
            filename=payload.filename,
            auto_register=payload.auto_register,
        )
        return {
            "job": job,
            "jobs": download_manager.list_jobs(),
            "incomplete": download_manager.list_incomplete_downloads(),
        }
    except DownloadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/models/downloads")
def api_list_model_downloads() -> dict[str, Any]:
    return {
        "jobs": download_manager.list_jobs(),
        "incomplete": download_manager.list_incomplete_downloads(),
        "local_files": _local_model_files_info(),
        "models": [_sanitize_model(m) for m in storage.get_models()],
    }


@app.post("/api/models/downloads/{job_id}/cancel")
def api_cancel_model_download(job_id: str) -> dict[str, Any]:
    job = download_manager.cancel_download(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Téléchargement introuvable.")
    return {
        "job": job,
        "jobs": download_manager.list_jobs(),
        "incomplete": download_manager.list_incomplete_downloads(),
    }


@app.delete("/api/models/incomplete-downloads/{filename}")
def api_discard_incomplete_download(filename: str) -> dict[str, Any]:
    try:
        deleted = download_manager.discard_incomplete_download(filename)
    except DownloadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="Téléchargement incomplet introuvable.")
    return {"incomplete": download_manager.list_incomplete_downloads()}


@app.delete("/api/models/local-files/{filename}")
def api_delete_local_model_file(filename: str) -> dict[str, Any]:
    try:
        deleted = delete_local_model_file(filename)
    except DownloadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="Fichier introuvable.")
    return {"local_files": _local_model_files_info()}


@app.post("/api/backup/export")
def api_backup_export() -> dict[str, Any]:
    try:
        return backup.export_backup()
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Impossible de créer la sauvegarde : {exc}") from exc


@app.get("/api/backup/download/{filename}")
def api_backup_download(filename: str) -> FileResponse:
    path = backup.backup_file_path(filename)
    if path is None:
        raise HTTPException(status_code=404, detail="Sauvegarde introuvable.")
    return FileResponse(path, media_type="application/zip", filename=filename)


@app.post("/api/backup/restore")
async def api_backup_restore(request: Request) -> dict[str, Any]:
    raw = await request.body()
    try:
        result = backup.restore_backup(raw)
    except backup.BackupError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Restauration impossible : {exc}") from exc
    result["plugins"] = plugin_manager.reload()
    return result


@app.post("/api/config")
def api_update_config(payload: ConfigPayload) -> dict[str, Any]:
    cfg = storage.get_config()
    plugins_changed = False
    if payload.active_model_id is not None:
        cfg["active_model_id"] = payload.active_model_id
    if payload.theme is not None:
        cfg["theme"] = payload.theme
    if payload.theme_accent is not None:
        cfg["theme_accent"] = payload.theme_accent
    if payload.theme_high_contrast is not None:
        cfg["theme_high_contrast"] = payload.theme_high_contrast
    if payload.theme_variant is not None:
        cfg["theme_variant"] = payload.theme_variant
    if payload.ui_density is not None:
        cfg["ui_density"] = payload.ui_density
    if payload.system_prompt is not None:
        cfg["system_prompt"] = payload.system_prompt
    if payload.temperature is not None:
        cfg["temperature"] = payload.temperature
    if payload.agent_mode_default is not None:
        cfg["agent_mode_default"] = payload.agent_mode_default
    if payload.max_agent_steps is not None:
        cfg["max_agent_steps"] = payload.max_agent_steps
    if payload.active_profile_id is not None:
        if payload.active_profile_id not in {p["id"] for p in storage.get_profiles()}:
            raise HTTPException(status_code=400, detail="Profil inconnu.")
        cfg["active_profile_id"] = payload.active_profile_id
    if payload.memory_enabled is not None:
        cfg["memory_enabled"] = payload.memory_enabled
    if payload.auto_summary_enabled is not None:
        cfg["auto_summary_enabled"] = payload.auto_summary_enabled
    if payload.check_updates is not None:
        cfg["check_updates"] = payload.check_updates
    if payload.gguf_context_size is not None:
        cfg["gguf_context_size"] = payload.gguf_context_size
    if payload.gguf_gpu_layers is not None:
        cfg["gguf_gpu_layers"] = payload.gguf_gpu_layers
    if payload.voice_model is not None:
        cfg["voice_model"] = payload.voice_model
    if payload.voice_language is not None:
        cfg["voice_language"] = payload.voice_language
    if payload.confirm_dangerous_tools is not None:
        cfg["confirm_dangerous_tools"] = payload.confirm_dangerous_tools
    if payload.plugin_permissions is not None:
        cleaned_permissions: dict[str, str] = {}
        for plugin_id, level in payload.plugin_permissions.items():
            key = str(plugin_id).strip()
            if key and level in ("ask", "allow", "block"):
                cleaned_permissions[key] = level
        cfg["plugin_permissions"] = cleaned_permissions
    if payload.tool_permissions is not None:
        cleaned_tools: dict[str, str] = {}
        for tool_name, level in payload.tool_permissions.items():
            key = str(tool_name).strip()
            if key and level in ("ask", "allow", "block"):
                cleaned_tools[key] = level
        cfg["tool_permissions"] = cleaned_tools
    if payload.max_context_chars is not None:
        cfg["max_context_chars"] = payload.max_context_chars
    if payload.enabled_plugins is not None:
        new_enabled = list(dict.fromkeys(payload.enabled_plugins))
        plugins_changed = set(new_enabled) != set(cfg.get("enabled_plugins", []))
        cfg["enabled_plugins"] = new_enabled
    storage.save_config(cfg)
    if plugins_changed:  # reloading re-imports modules and resets their in-memory state
        plugin_manager.reload()
    return {"config": cfg, "plugins": plugin_manager.list_plugins()}


@app.post("/api/plugins/reload")
def api_reload_plugins() -> dict[str, Any]:
    return {"plugins": plugin_manager.reload()}


@app.post("/api/plugins/create")
def api_create_plugin(payload: PluginCreatePayload) -> dict[str, Any]:
    safe_id = re.sub(r"[^a-zA-Z0-9_]", "_", payload.id.strip().lower()).strip("_")
    safe_tool = re.sub(r"[^a-zA-Z0-9_]", "_", payload.tool_name.strip().lower()).strip("_")
    if not safe_id or not safe_tool:
        raise HTTPException(status_code=400, detail="Identifiant de plugin ou d'outil invalide.")

    target = storage.PLUGINS_DIR / f"{safe_id}.py"
    if target.exists():
        raise HTTPException(status_code=409, detail=f"Le fichier plugins/{safe_id}.py existe déjà.")

    plugin_name = re.sub(r"\s+", " ", payload.name).strip()[:80] or safe_id
    plugin_desc = re.sub(r"\s+", " ", payload.description).strip()[:300]
    tool_desc = re.sub(r"\s+", " ", payload.tool_description).strip()[:300]

    # Every user-provided text goes through repr(): it can never break out of the generated code.
    code = f'''"""Plugin personnalisé généré par Baub LLM."""

from typing import Any

PLUGIN_NAME = {plugin_name!r}

PLUGIN_INFO = {{
    "id": "{safe_id}",
    "name": {plugin_name!r},
    "description": {plugin_desc!r},
    "version": "1.0.0",
}}


def run_tool(arguments: dict[str, Any]) -> str:
    entree = arguments.get("input", "")
    # TODO: Implémentez votre logique ici
    return f"[{{PLUGIN_NAME}}] Reçu : {{entree}}"


TOOLS = [
    {{
        "name": "{safe_tool}",
        "description": {tool_desc!r},
        "parameters": {{
            "type": "object",
            "properties": {{
                "input": {{"type": "string", "description": "Paramètre d'entrée"}}
            }},
            "required": ["input"],
        }},
        "dangerous": True,  # demande une confirmation avant exécution (retirez cette ligne si l'outil est inoffensif)
        "handler": run_tool,
    }}
]
'''
    target.write_text(code, encoding="utf-8")

    cfg = storage.get_config()
    enabled = list(cfg.get("enabled_plugins", []))
    if safe_id not in enabled:
        enabled.append(safe_id)
        cfg["enabled_plugins"] = enabled
        storage.save_config(cfg)

    return {"file": f"plugins/{safe_id}.py", "plugins": plugin_manager.reload(), "config": cfg}


@app.post("/api/tasks")
def api_add_task(payload: TaskPayload) -> dict[str, Any]:
    tasks = storage.get_tasks()
    tasks.append(
        {
            "id": f"task-{str(uuid.uuid4())[:6]}",
            "title": payload.title.strip(),
            "prompt": payload.prompt.strip(),
            "use_agent": payload.use_agent,
        }
    )
    storage.save_tasks(tasks)
    return {"tasks": tasks}


@app.delete("/api/tasks/{task_id}")
def api_delete_task(task_id: str) -> dict[str, Any]:
    tasks = [t for t in storage.get_tasks() if t["id"] != task_id]
    storage.save_tasks(tasks)
    return {"tasks": tasks}


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


if __name__ == "__main__":
    storage.ensure_dirs()
    setup_logging()
    url = "http://127.0.0.1:8000"
    print(f"Baub LLM démarré sur {url}")
    print("Fermez cette fenêtre pour arrêter le serveur.")
    if os.environ.get("NO_BROWSER") != "1":
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=False)
