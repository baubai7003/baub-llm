"""Sandboxed local file operations inside workspace_agent/."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import storage

PLUGIN_INFO = {
    "id": "files_local",
    "name": "Fichiers Locaux (Agent)",
    "description": "Permet à l'agent de lister, lire et écrire des fichiers dans le dossier workspace_agent/.",
    "version": "1.1.0",
}

MAX_READ_BYTES = 16_384
MAX_READ_CHARS = 8_000
MAX_UNDO_BYTES = 256_000


def _safe_path(rel_path: str) -> Path:
    root = storage.AGENT_WORKSPACE_DIR.resolve()
    root.mkdir(parents=True, exist_ok=True)
    target = (root / rel_path).resolve()
    if target != root and root not in target.parents:
        raise ValueError("Accès refusé : le chemin sort du dossier workspace_agent/.")
    return target


def list_files(arguments: dict[str, Any]) -> str:
    root = storage.AGENT_WORKSPACE_DIR
    root.mkdir(parents=True, exist_ok=True)
    items = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    if not items:
        return "Le dossier workspace_agent/ est actuellement vide."
    return "Fichiers dans workspace_agent/ :\n" + "\n".join(f"- {item}" for item in items)


def read_file_tool(arguments: dict[str, Any]) -> str:
    path_str = str(arguments.get("path", "")).strip()
    if not path_str:
        return "Erreur : chemin manquant."
    target = _safe_path(path_str)
    if not target.exists() or not target.is_file():
        return f"Fichier introuvable : {path_str}"

    size = target.stat().st_size
    with target.open("rb") as f:
        raw = f.read(MAX_READ_BYTES + 1)

    if b"\x00" in raw[:1024]:
        return f"Erreur : '{path_str}' semble être un fichier binaire et ne peut pas être lu en texte."

    truncated = len(raw) > MAX_READ_BYTES
    text = raw[:MAX_READ_BYTES].decode("utf-8", errors="replace")
    if len(text) > MAX_READ_CHARS:
        text = text[:MAX_READ_CHARS]
        truncated = True

    if truncated:
        return f"{text}\n\n[... fichier tronqué, taille totale : {size} octets]"
    return text


def write_file_tool(arguments: dict[str, Any]) -> str:
    path_str = str(arguments.get("path", "")).strip()
    content = str(arguments.get("content", ""))
    if not path_str:
        return "Erreur : chemin manquant."
    target = _safe_path(path_str)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Fichier écrit avec succès : workspace_agent/{path_str}"


def snapshot_write(arguments: dict[str, Any]) -> dict[str, Any] | None:
    path_str = str(arguments.get("path", "")).strip()
    if not path_str:
        return None
    try:
        target = _safe_path(path_str)
    except ValueError:
        return None
    if not target.exists():
        return {"path": path_str, "existed": False}
    if not target.is_file():
        return None
    raw = target.read_bytes()
    if len(raw) > MAX_UNDO_BYTES or b"\x00" in raw[:1024]:
        return None
    return {"path": path_str, "existed": True, "content": raw.decode("utf-8", errors="replace")}


def undo_write(snapshot: Any) -> str:
    if not isinstance(snapshot, dict):
        return "Erreur : instantané d'annulation invalide."
    path_str = str(snapshot.get("path", "")).strip()
    if not path_str:
        return "Erreur : chemin d'annulation manquant."
    target = _safe_path(path_str)
    if snapshot.get("existed"):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(str(snapshot.get("content") or ""), encoding="utf-8")
        return f"Fichier restauré dans son état précédent : workspace_agent/{path_str}"
    if target.exists() and target.is_file():
        target.unlink()
        return f"Création annulée : workspace_agent/{path_str} supprimé."
    return f"Rien à annuler : workspace_agent/{path_str} n'existe plus."


TOOLS = [
    {
        "name": "list_files",
        "description": "Liste tous les fichiers dans le dossier sécurisé workspace_agent/.",
        "parameters": {"type": "object", "properties": {}},
        "handler": list_files,
    },
    {
        "name": "read_local_file",
        "description": "Lit le contenu d'un fichier dans workspace_agent/.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Chemin relatif du fichier (ex: rapport.txt)"}
            },
            "required": ["path"],
        },
        "handler": read_file_tool,
    },
    {
        "name": "write_local_file",
        "dangerous": True,
        "description": "Crée ou met à jour un fichier dans workspace_agent/.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Chemin relatif du fichier (ex: resume.md)"},
                "content": {"type": "string", "description": "Contenu texte à écrire"},
            },
            "required": ["path", "content"],
        },
        "handler": write_file_tool,
        "snapshot": snapshot_write,
        "undo": undo_write,
    },
]
