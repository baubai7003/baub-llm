import json

import attachments
import storage


def _attachments_dir():
    return storage.DATA_DIR / "attachments"


def _conversation_with_attachment(text: str, name: str = "notes.txt"):
    attachments._PENDING.clear()
    info = attachments.save_upload(name, text.encode("utf-8"))
    taken = attachments.take([info["id"]], 10_000)
    conv = {
        "id": "conv-1",
        "title": "Test",
        "created_at": "2026-01-01T00:00:00",
        "messages": [{"role": "user", "content": "Lis ça", "attachments": taken}],
    }
    return conv, taken


def test_attachment_text_lives_in_its_own_file_not_in_conversations_json(isolated_storage):
    conv, taken = _conversation_with_attachment("Le code secret est 4242.")
    storage.save_conversations([conv])

    # le JSON sur disque ne contient plus le texte, seulement les métadonnées
    raw = storage.CONVERSATIONS_FILE.read_text(encoding="utf-8")
    assert "4242" not in raw
    meta = json.loads(raw)[0]["messages"][0]["attachments"][0]
    assert "text" not in meta and meta["name"] == "notes.txt" and meta["id"]

    # le texte est dans data/attachments/<id>.txt
    path = _attachments_dir() / f"{meta['id']}.txt"
    assert path.read_text(encoding="utf-8") == "Le code secret est 4242."

    # l'appelant n'a pas été muté et la relecture restitue le texte
    assert taken[0]["text"] == "Le code secret est 4242."
    reloaded = storage.get_conversations()[0]["messages"][0]
    assert reloaded["attachments"][0]["text"] == "Le code secret est 4242."
    assert "4242" in attachments.model_text(reloaded)


def test_legacy_inline_attachments_are_migrated_on_next_save(isolated_storage):
    legacy = [
        {
            "id": "conv-old",
            "title": "Ancienne",
            "created_at": "2025-01-01T00:00:00",
            "messages": [
                {
                    "role": "user",
                    "content": "Résume",
                    "attachments": [{"name": "vieux.txt", "text": "ancien contenu 9999", "chars": 18, "truncated": False}],
                }
            ],
        }
    ]
    storage.CONVERSATIONS_FILE.write_text(json.dumps(legacy, ensure_ascii=False), encoding="utf-8")

    # avant migration : le texte reste lisible
    loaded = storage.get_conversations()
    assert "9999" in attachments.model_text(loaded[0]["messages"][0])

    # premier enregistrement : migration automatique
    storage.save_conversations(loaded)
    raw = storage.CONVERSATIONS_FILE.read_text(encoding="utf-8")
    assert "9999" not in raw
    meta = json.loads(raw)[0]["messages"][0]["attachments"][0]
    assert meta["name"] == "vieux.txt" and meta["id"]
    path = _attachments_dir() / f"{meta['id']}.txt"
    assert path.read_text(encoding="utf-8") == "ancien contenu 9999"
    assert storage.get_conversations()[0]["messages"][0]["attachments"][0]["text"] == "ancien contenu 9999"

    # idempotent : un nouvel enregistrement garde le même id et le même fichier
    storage.save_conversations(storage.get_conversations())
    assert json.loads(storage.CONVERSATIONS_FILE.read_text(encoding="utf-8"))[0]["messages"][0]["attachments"][0]["id"] == meta["id"]
    assert [p.name for p in _attachments_dir().iterdir()] == [f"{meta['id']}.txt"]


def test_deleted_or_edited_attachments_are_pruned(isolated_storage):
    conv1, _ = _conversation_with_attachment("premier contenu")
    conv2, _ = _conversation_with_attachment("second contenu", "autre.txt")
    storage.save_conversations([conv1, conv2])
    assert len(list(_attachments_dir().glob("*.txt"))) == 2

    # suppression d'une discussion : son fichier disparaît
    storage.save_conversations([conv1])
    files = list(_attachments_dir().glob("*.txt"))
    assert len(files) == 1 and files[0].read_text(encoding="utf-8") == "premier contenu"
    assert storage.get_conversations()[0]["messages"][0]["attachments"][0]["text"] == "premier contenu"


def test_invalid_attachment_id_cannot_escape_the_attachments_folder(isolated_storage):
    evil = {
        "id": "conv-evil",
        "title": "Evil",
        "created_at": "x",
        "messages": [
            {
                "role": "user",
                "content": "x",
                "attachments": [{"id": "../../hors-dossier", "name": "a.txt", "text": "données", "chars": 6, "truncated": False}],
            }
        ],
    }
    storage.save_conversations([evil])
    meta = json.loads(storage.CONVERSATIONS_FILE.read_text(encoding="utf-8"))[0]["messages"][0]["attachments"][0]
    assert meta["id"] != "../../hors-dossier" and not (storage.DATA_DIR.parent / "hors-dossier.txt").exists()
    assert (_attachments_dir() / f"{meta['id']}.txt").read_text(encoding="utf-8") == "données"
    assert attachments.load_text("../../hors-dossier") is None


def test_missing_text_file_degrades_gracefully(isolated_storage):
    conv, taken = _conversation_with_attachment("contenu à perdre")
    storage.save_conversations([conv])
    for path in _attachments_dir().glob("*.txt"):
        path.unlink()
    msg = storage.get_conversations()[0]["messages"][0]
    assert "text" not in msg["attachments"][0]
    assert "Lis ça" in attachments.model_text(msg)
