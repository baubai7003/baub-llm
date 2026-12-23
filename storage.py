"""Simple JSON file storage for models, config, tasks, and conversations."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import shutil
import sys
import tempfile
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import attachments
import secret_store

IS_FROZEN = getattr(sys, "frozen", False)
BASE_DIR = Path(sys.executable).resolve().parent if IS_FROZEN else Path(__file__).resolve().parent
BUNDLE_DIR = Path(getattr(sys, "_MEIPASS", BASE_DIR))

DATA_DIR = BASE_DIR / "data"
PLUGINS_DIR = BASE_DIR / "plugins"
AGENT_WORKSPACE_DIR = BASE_DIR / "workspace_agent"
MODELS_LOCAL_DIR = BASE_DIR / "models_locaux"
DOCUMENTS_DIR = BASE_DIR / "documents"

MODELS_FILE = DATA_DIR / "models.json"
CONFIG_FILE = DATA_DIR / "config.json"
TASKS_FILE = DATA_DIR / "tasks.json"
CONVERSATIONS_FILE = DATA_DIR / "conversations.json"
USAGE_FILE = DATA_DIR / "usage_stats.json"
USAGE_MAX_ENTRIES = 500

_STORAGE_LOCK = threading.RLock()
_DIRS_READY = False

log = logging.getLogger("baub.storage")

DEFAULT_MODELS: list[dict[str, Any]] = [
    {
        "id": "demo-local",
        "name": "Mode Démo (Hors-ligne)",
        "provider": "mock",
        "location": "local",
        "base_url": "",
        "model_name": "demo-assistant",
        "api_key": "",
        "description": "Assistant de test sans IA externe pour tester l'interface, l'agent et les plugins.",
    },
    {
        "id": "ollama-default",
        "name": "Ollama Local (llama3.2)",
        "provider": "ollama",
        "location": "local",
        "base_url": "http://localhost:11434",
        "model_name": "llama3.2",
        "api_key": "",
        "description": "Modèle local exécuté via Ollama sur votre PC.",
    },
    {
        "id": "server-openai-template",
        "name": "Serveur Distant (API OpenAI-compatible)",
        "provider": "openai_compatible",
        "location": "server",
        "base_url": "https://api.openai.com/v1",
        "model_name": "gpt-4o-mini",
        "api_key": "",
        "description": "Modèle hébergé sur un serveur distant (OpenAI, vLLM, Groq, OpenRouter, etc.).",
    },
]

DEFAULT_CONFIG: dict[str, Any] = {
    "active_model_id": "demo-local",
    "theme": "light",
    "theme_accent": "teal",
    "theme_high_contrast": False,
    "theme_variant": "classic",
    "ui_density": "comfortable",
    "system_prompt": (
        "Tu es un assistant personnel utile, clair et concis. "
        "Réponds en français sauf si l'utilisateur écrit dans une autre langue."
    ),
    "temperature": 0.7,
    "agent_mode_default": True,
    "max_agent_steps": 6,
    "max_context_chars": 24000,
    "confirm_dangerous_tools": True,
    "plugin_permissions": {},
    "tool_permissions": {},
    "last_run_version": "",
    "gguf_context_size": 4096,
    "gguf_gpu_layers": -1,
    "voice_model": "small",
    "voice_language": "fr",
    "memory_enabled": True,
    "auto_summary_enabled": True,
    "check_updates": True,
    "active_profile_id": "default",
    "custom_profiles": [],
    "enabled_plugins": [
        "calculator",
        "notes_tasks",
        "files_local",
        "web_fetch",
        "rag_docs",
        "web_search",
        "memory_tools",
    ],
}

BUILTIN_PROFILES: list[dict[str, Any]] = [
    {"id": "default", "name": "Assistant (par défaut)", "prompt": "", "builtin": True},
    {
        "id": "translator",
        "name": "Traducteur",
        "prompt": (
            "Tu es un traducteur professionnel. Traduis fidèlement le texte de l'utilisateur (français vers anglais "
            "et inversement par défaut, ou la langue demandée), sans commentaire superflu. Respecte le ton et la mise en forme."
        ),
        "builtin": True,
    },
    {
        "id": "developer",
        "name": "Développeur",
        "prompt": (
            "Tu es un ingénieur logiciel senior. Réponds avec du code correct et lisible, explique brièvement tes choix, "
            "signale les cas limites et les risques de sécurité. Pose une question si la demande est ambiguë."
        ),
        "builtin": True,
    },
    {
        "id": "teacher",
        "name": "Professeur",
        "prompt": (
            "Tu es un professeur patient. Explique pas à pas avec des exemples simples, vérifie la compréhension "
            "et propose un petit exercice à la fin quand c'est utile."
        ),
        "builtin": True,
    },
    {
        "id": "writer",
        "name": "Rédacteur",
        "prompt": (
            "Tu es un rédacteur professionnel. Améliore la clarté, la grammaire et le style en gardant le sens ; "
            "propose des alternatives courtes quand c'est utile. Écris en français soigné."
        ),
        "builtin": True,
    },
    {
        "id": "concise",
        "name": "Réponses courtes",
        "prompt": "Réponds de façon très concise : l'essentiel en quelques phrases, sans introduction ni conclusion.",
        "builtin": True,
    },
]

DEFAULT_TASKS: list[dict[str, Any]] = [
    {
        "id": "task-calc",
        "title": "Calcul rapide",
        "prompt": "Calcule (125 * 48) + 320 et explique brièvement le résultat.",
        "use_agent": True,
    },
    {
        "id": "task-notes",
        "title": "Voir mes notes & tâches",
        "prompt": "Liste toutes mes notes et tâches actuelles, et résume ce qu'il reste à faire.",
        "use_agent": True,
    },
    {
        "id": "task-files",
        "title": "Lister mes fichiers agent",
        "prompt": "Liste les fichiers disponibles dans mon dossier workspace_agent.",
        "use_agent": True,
    },
]


def ensure_dirs() -> None:
    """Ensure required application directories and default JSON files exist.

    The work is done once per process (cheap no-op afterwards).
    """
    global _DIRS_READY
    if _DIRS_READY and DATA_DIR.exists():
        return
    with _STORAGE_LOCK:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        PLUGINS_DIR.mkdir(parents=True, exist_ok=True)
        AGENT_WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
        MODELS_LOCAL_DIR.mkdir(parents=True, exist_ok=True)
        DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)

        # Copy bundled starter plugins if plugins/ is empty (useful when running as .exe)
        bundled_plugins = BUNDLE_DIR / "plugins"
        if IS_FROZEN and bundled_plugins.exists() and not any(PLUGINS_DIR.glob("*.py")):
            for src in bundled_plugins.glob("*.py"):
                shutil.copy2(src, PLUGINS_DIR / src.name)

        if not MODELS_FILE.exists():
            write_json(MODELS_FILE, DEFAULT_MODELS)
        if not CONFIG_FILE.exists():
            write_json(CONFIG_FILE, DEFAULT_CONFIG)
        if not TASKS_FILE.exists():
            write_json(TASKS_FILE, DEFAULT_TASKS)
        if not CONVERSATIONS_FILE.exists():
            write_json(CONVERSATIONS_FILE, [])
        if not USAGE_FILE.exists():
            write_json(USAGE_FILE, [])
        _DIRS_READY = True


def read_json(path: Path, default: Any = None) -> Any:
    """Read a JSON file safely, backing up corrupted data if needed."""
    with _STORAGE_LOCK:
        if not path.exists():
            return default
        try:
            with path.open("r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            backup = path.with_suffix(f"{path.suffix}.corrupted.{int(datetime.now().timestamp())}.bak")
            try:
                shutil.copy2(path, backup)
                log.error("Fichier JSON illisible : %s (copie de sauvegarde : %s)", path.name, backup.name)
            except OSError:
                log.error("Fichier JSON illisible : %s (sauvegarde impossible)", path.name)
            return default


def write_json(path: Path, data: Any) -> None:
    """Write data to a JSON file atomically using a temporary file and replace."""
    with _STORAGE_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=".tmp", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, path)
        except Exception:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)
            raise


def get_models() -> list[dict[str, Any]]:
    ensure_dirs()
    models = read_json(MODELS_FILE, DEFAULT_MODELS)
    return [
        {**m, "api_key": secret_store.unprotect(str(m.get("api_key") or ""))} if isinstance(m, dict) else m
        for m in models
    ]


def save_models(models: list[dict[str, Any]]) -> None:
    ensure_dirs()
    stored = []
    for m in models:
        if isinstance(m, dict) and m.get("api_key"):
            m = {**m, "api_key": secret_store.protect(str(m["api_key"]))}
        stored.append(m)
    write_json(MODELS_FILE, stored)


def get_config() -> dict[str, Any]:
    ensure_dirs()
    cfg = read_json(CONFIG_FILE, {})
    if not isinstance(cfg, dict):
        cfg = {}
    merged = {**DEFAULT_CONFIG, **cfg}
    if isinstance(merged.get("brave_api_key"), str):
        merged["brave_api_key"] = secret_store.unprotect(merged["brave_api_key"])
    return merged


def save_config(config: dict[str, Any]) -> None:
    ensure_dirs()
    stored = dict(config)
    if isinstance(stored.get("brave_api_key"), str) and stored["brave_api_key"]:
        stored["brave_api_key"] = secret_store.protect(stored["brave_api_key"])
    write_json(CONFIG_FILE, stored)


def get_profiles() -> list[dict[str, Any]]:
    """Built-in profiles followed by the user's own profiles."""
    custom = get_config().get("custom_profiles") or []
    return [*BUILTIN_PROFILES, *[{**p, "builtin": False} for p in custom if isinstance(p, dict) and p.get("id")]]


def get_tasks() -> list[dict[str, Any]]:
    ensure_dirs()
    return read_json(TASKS_FILE, DEFAULT_TASKS)


def save_tasks(tasks: list[dict[str, Any]]) -> None:
    ensure_dirs()
    write_json(TASKS_FILE, tasks)


def _normalize_conversation(conv: dict[str, Any]) -> dict[str, Any]:
    if "pinned" not in conv:
        conv = {**conv, "pinned": False}
    if "archived" not in conv:
        conv = {**conv, "archived": False}
    return conv


def get_conversations() -> list[dict[str, Any]]:
    ensure_dirs()
    raw = read_json(CONVERSATIONS_FILE, [])
    conversations = [_normalize_conversation(c) for c in raw if isinstance(c, dict)]
    return attachments.hydrate_conversations(conversations)


def save_conversations(conversations: list[dict[str, Any]]) -> None:
    ensure_dirs()
    with _STORAGE_LOCK:
        externalized = attachments.externalize_conversations(conversations)
        write_json(CONVERSATIONS_FILE, externalized)
        attachments.prune_unreferenced(externalized)


def get_usage_entries() -> list[dict[str, Any]]:
    ensure_dirs()
    entries = read_json(USAGE_FILE, [])
    return entries if isinstance(entries, list) else []


def append_usage_entry(entry: dict[str, Any]) -> None:
    ensure_dirs()
    with _STORAGE_LOCK:
        entries = get_usage_entries()
        entries.append(entry)
        write_json(USAGE_FILE, entries[-USAGE_MAX_ENTRIES:])


def clear_usage_entries() -> None:
    ensure_dirs()
    write_json(USAGE_FILE, [])


def create_conversation(title: str = "Nouvelle discussion") -> dict[str, Any]:
    conversations = get_conversations()
    conv = {
        "id": uuid.uuid4().hex[:12],
        "title": title,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "pinned": False,
        "archived": False,
        "messages": [],
    }
    conversations.insert(0, conv)
    save_conversations(conversations)
    return conv
