"""Journal of agent tool actions, with optional undo snapshots."""

from __future__ import annotations

import threading
import uuid
from datetime import datetime
from typing import Any

import storage

MAX_ENTRIES = 200
MAX_RESULT_CHARS = 4000

_LOCK = threading.RLock()


def journal_file():
    return storage.DATA_DIR / "agent_journal.json"


def _load() -> list[dict[str, Any]]:
    data = storage.read_json(journal_file(), [])
    if not isinstance(data, list):
        return []
    return [e for e in data if isinstance(e, dict) and e.get("id")]


def _save(entries: list[dict[str, Any]]) -> None:
    storage.write_json(journal_file(), entries[-MAX_ENTRIES:])


def public_entry(entry: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in entry.items() if not k.startswith("_")}


def list_entries() -> list[dict[str, Any]]:
    """Most recent first."""
    with _LOCK:
        return [public_entry(e) for e in reversed(_load())]


def find_entry(entry_id: str, include_private: bool = False) -> dict[str, Any] | None:
    with _LOCK:
        entry = next((e for e in _load() if e.get("id") == entry_id), None)
    if entry is None:
        return None
    return entry if include_private else public_entry(entry)


def record(
    *,
    tool: str,
    plugin_id: str | None,
    arguments: dict[str, Any],
    result: str,
    status: str,
    conversation_id: str | None = None,
    undoable: bool = False,
    snapshot: Any = None,
) -> dict[str, Any]:
    now = datetime.now().isoformat(timespec="seconds")
    entry: dict[str, Any] = {
        "id": uuid.uuid4().hex[:12],
        "ts": now,
        "conversation_id": conversation_id,
        "tool": tool,
        "plugin_id": plugin_id,
        "arguments": arguments if isinstance(arguments, dict) else {},
        "result": str(result or "")[:MAX_RESULT_CHARS],
        "status": status,
        "undoable": bool(undoable and snapshot is not None),
        "undone": False,
        "undone_at": None,
        "undo_result": None,
    }
    if entry["undoable"]:
        entry["_snapshot"] = snapshot
    with _LOCK:
        entries = _load()
        entries.append(entry)
        _save(entries)
    return public_entry(entry)


def mark_undone(entry_id: str, undo_result: str) -> dict[str, Any] | None:
    with _LOCK:
        entries = _load()
        entry = next((e for e in entries if e.get("id") == entry_id), None)
        if entry is None:
            return None
        entry["undone"] = True
        entry["undone_at"] = datetime.now().isoformat(timespec="seconds")
        entry["undo_result"] = str(undo_result or "")[:MAX_RESULT_CHARS]
        _save(entries)
        return public_entry(entry)


def clear_entries() -> None:
    with _LOCK:
        _save([])
