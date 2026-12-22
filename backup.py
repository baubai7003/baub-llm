"""Backup and restore of user data (settings, models, conversations, attachments, memory, tasks, usage)."""

from __future__ import annotations

import contextlib
import io
import json
import re
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import storage

BACKUP_DIR_NAME = "sauvegardes"
MAX_BACKUP_BYTES = 100 * 1024 * 1024
MAX_JSON_BYTES = 20 * 1024 * 1024
KEEP_BACKUPS = 10
JSON_FILES: dict[str, type] = {
    "config.json": dict,
    "models.json": list,
    "conversations.json": list,
    "tasks.json": list,
    "usage_stats.json": list,
    "memory.json": list,
    "agent_journal.json": list,
}
_META_NAME = "backup_meta.json"
_ATTACHMENT_RE = re.compile(r"^attachments/([0-9a-f]{6,40}\.(?:txt|png|jpg|webp))$")
_BACKUP_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\.zip$")


class BackupError(ValueError):
    """The backup cannot be restored (invalid or unsupported archive)."""


def backups_dir() -> Path:
    return storage.DATA_DIR / BACKUP_DIR_NAME


def _prune_backups(folder: Path, keep: int = KEEP_BACKUPS) -> None:
    backups = sorted(
        (p for p in folder.iterdir() if p.is_file() and _BACKUP_NAME_RE.match(p.name)),
        key=lambda p: p.name,
        reverse=True,
    )
    for old in backups[keep:]:
        with contextlib.suppress(OSError):
            old.unlink()


def export_backup(reason: str = "manual") -> dict[str, Any]:
    """Write a zip of all user data into data/sauvegardes/ and return its info."""
    storage.ensure_dirs()
    folder = backups_dir()
    folder.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    filename = f"sauvegarde_baub_{now.strftime('%Y%m%d_%H%M%S_%f')}.zip"
    target = folder / filename
    meta = {"app": "Baub LLM", "format": 1, "created_at": now.isoformat(timespec="seconds"), "reason": reason}
    data_dir = storage.DATA_DIR
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(_META_NAME, json.dumps(meta, ensure_ascii=False, indent=2))
        for name in JSON_FILES:
            path = data_dir / name
            if path.is_file():
                zf.write(path, name)
        attachments_dir = data_dir / "attachments"
        if attachments_dir.is_dir():
            for path in sorted(attachments_dir.iterdir()):
                if path.is_file() and _ATTACHMENT_RE.match(f"attachments/{path.name}"):
                    zf.write(path, f"attachments/{path.name}")
    target.write_bytes(buf.getvalue())
    _prune_backups(folder)
    return {
        "filename": filename,
        "path": str(target),
        "size_bytes": target.stat().st_size,
        "created_at": meta["created_at"],
        "reason": reason,
    }


def backup_file_path(filename: str) -> Path | None:
    if not _BACKUP_NAME_RE.match(filename or "") or ".." in filename:
        return None
    folder = backups_dir().resolve()
    path = (folder / filename).resolve()
    if path.parent != folder or not path.is_file():
        return None
    return path


def restore_backup(raw: bytes) -> dict[str, Any]:
    """Replace current user data with a backup zip (a safety copy of current data is created first)."""
    if not raw:
        raise BackupError("Fichier de sauvegarde vide.")
    if len(raw) > MAX_BACKUP_BYTES:
        raise BackupError("Fichier de sauvegarde trop volumineux (100 Mo maximum).")
    try:
        archive = zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile as exc:
        raise BackupError("Ce fichier n'est pas une sauvegarde Baub LLM valide (archive zip illisible).") from exc

    json_payloads: dict[str, Any] = {}
    attachments: list[tuple[str, bytes]] = []
    with archive:
        names = set(archive.namelist())
        for name, expected in JSON_FILES.items():
            if name not in names:
                continue
            if archive.getinfo(name).file_size > MAX_JSON_BYTES:
                raise BackupError(f"Fichier {name} trop volumineux dans la sauvegarde.")
            try:
                payload = json.loads(archive.read(name).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError, zipfile.BadZipFile, OSError) as exc:
                raise BackupError(f"Fichier {name} illisible dans la sauvegarde.") from exc
            if not isinstance(payload, expected):
                raise BackupError(f"Fichier {name} invalide dans la sauvegarde.")
            json_payloads[name] = payload
        if not json_payloads:
            raise BackupError("Cette archive ne contient aucune donnée Baub LLM.")
        for name in archive.namelist():
            match = _ATTACHMENT_RE.match(name)
            if match:
                attachments.append((match.group(1), archive.read(name)))

    storage.ensure_dirs()
    safety = export_backup(reason="pre_restore")
    data_dir = storage.DATA_DIR
    for name, payload in json_payloads.items():
        storage.write_json(data_dir / name, payload)
    if "conversations.json" in json_payloads:
        folder = data_dir / "attachments"
        folder.mkdir(parents=True, exist_ok=True)
        for old in list(folder.iterdir()):
            if old.is_file() and _ATTACHMENT_RE.match(f"attachments/{old.name}"):
                with contextlib.suppress(OSError):
                    old.unlink()
        for attachment_name, content in attachments:
            (folder / attachment_name).write_bytes(content)
    return {
        "restored_files": sorted(json_payloads),
        "attachments": len(attachments),
        "safety_backup": safety["filename"],
    }


def ensure_version_backup(current_version: str, had_data: bool = True) -> dict[str, Any] | None:
    """Create an automatic backup before recording a new application version.

    Called at startup: when the stored version differs (or is missing on an existing
    installation), user data is backed up once before the version marker is updated.
    """
    cfg = storage.get_config()
    previous = str(cfg.get("last_run_version") or "").strip()
    if previous == current_version:
        return None
    if not previous and not had_data:
        cfg["last_run_version"] = current_version
        storage.save_config(cfg)
        return None
    info = export_backup(reason="auto_update")
    cfg["last_run_version"] = current_version
    storage.save_config(cfg)
    return info
