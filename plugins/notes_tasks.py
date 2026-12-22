"""Personal notes and to-do tasks plugin stored in data/notes.json."""

from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import storage

PLUGIN_INFO = {
    "id": "notes_tasks",
    "name": "Notes & Tâches",
    "description": "Gère vos notes personnelles et votre liste de tâches (ajout, lecture, validation, suppression).",
    "version": "1.1.0",
}


def _notes_file() -> Path:
    return storage.DATA_DIR / "notes.json"


def _load_notes() -> list[dict[str, Any]]:
    data = storage.read_json(_notes_file(), [])
    return data if isinstance(data, list) else []


def _save_notes(notes: list[dict[str, Any]]) -> None:
    storage.write_json(_notes_file(), notes)


def add_note(arguments: dict[str, Any]) -> str:
    title = str(arguments.get("title", "")).strip() or "Note sans titre"
    content = str(arguments.get("content", "")).strip()
    notes = _load_notes()
    note = {
        "id": str(uuid.uuid4())[:6],
        "title": title,
        "content": content,
        "done": False,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    notes.append(note)
    _save_notes(notes)
    return f"Note ajoutée (id={note['id']}) : {title}"


def list_notes(arguments: dict[str, Any]) -> str:
    notes = _load_notes()
    if not notes:
        return "Aucune note ou tâche enregistrée pour le moment."
    lines = []
    for n in notes:
        status = "FAIT" if n.get("done") else "À FAIRE"
        lines.append(f"- [{status}] (id={n['id']}) {n['title']}: {n.get('content', '')}")
    return "\n".join(lines)


def complete_note(arguments: dict[str, Any]) -> str:
    note_id = str(arguments.get("id", "")).strip()
    notes = _load_notes()
    for n in notes:
        if n["id"] == note_id:
            n["done"] = True
            _save_notes(notes)
            return f"Tâche '{n['title']}' (id={note_id}) marquée comme terminée."
    return f"Aucune note trouvée avec l'id '{note_id}'."


def delete_note(arguments: dict[str, Any]) -> str:
    note_id = str(arguments.get("id", "")).strip()
    notes = _load_notes()
    new_notes = [n for n in notes if n["id"] != note_id]
    if len(new_notes) == len(notes):
        return f"Aucune note trouvée avec l'id '{note_id}'."
    _save_notes(new_notes)
    return f"Note (id={note_id}) supprimée."


def snapshot_notes(arguments: dict[str, Any]) -> dict[str, Any]:
    return {"notes": _load_notes()}


def undo_notes(snapshot: Any) -> str:
    if not isinstance(snapshot, dict) or not isinstance(snapshot.get("notes"), list):
        return "Erreur : instantané d'annulation invalide."
    _save_notes(snapshot["notes"])
    return "Notes et tâches restaurées dans leur état précédent."


TOOLS = [
    {
        "name": "add_note",
        "description": "Ajoute une note ou une tâche personnelle.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Titre court de la note ou tâche"},
                "content": {"type": "string", "description": "Détails de la note ou tâche"},
            },
            "required": ["title"],
        },
        "handler": add_note,
        "snapshot": snapshot_notes,
        "undo": undo_notes,
    },
    {
        "name": "list_notes",
        "description": "Liste toutes les notes et tâches enregistrées.",
        "parameters": {"type": "object", "properties": {}},
        "handler": list_notes,
    },
    {
        "name": "complete_note",
        "description": "Marque une tâche comme terminée via son identifiant.",
        "parameters": {
            "type": "object",
            "properties": {
                "id": {"type": "string", "description": "Identifiant de la tâche"},
            },
            "required": ["id"],
        },
        "handler": complete_note,
        "snapshot": snapshot_notes,
        "undo": undo_notes,
    },
    {
        "name": "delete_note",
        "dangerous": True,
        "description": "Supprime une note ou tâche via son identifiant.",
        "parameters": {
            "type": "object",
            "properties": {
                "id": {"type": "string", "description": "Identifiant de la note à supprimer"},
            },
            "required": ["id"],
        },
        "handler": delete_note,
        "snapshot": snapshot_notes,
        "undo": undo_notes,
    },
]
