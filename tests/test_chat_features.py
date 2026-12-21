from pathlib import Path

import pytest

import attachments
import doc_reader

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

if not (Path(__file__).resolve().parent.parent / "static").is_dir():
    pytest.skip("dossier static/ absent (copie partielle du projet)", allow_module_level=True)


@pytest.fixture()
def env(isolated_storage, monkeypatch):
    import app as app_module

    static = isolated_storage / "static"
    static.mkdir()
    (static / "index.html").write_text("<html></html>", encoding="utf-8")
    monkeypatch.setattr(app_module, "STATIC_DIR", static)
    calls = []

    async def fake_run(**kwargs):
        calls.append(kwargs)
        return {"reply": f"réponse {len(calls)}", "steps": [], "usage": None}

    monkeypatch.setattr(app_module, "run_agent_chat", fake_run)
    attachments._PENDING.clear()
    with TestClient(app_module.app, base_url="http://127.0.0.1:8000") as c:
        yield c, calls


def _chat(client, message, **extra):
    return client.post("/api/chat", json={"message": message, "use_agent": False, **extra})


def _upload(client, name, content: bytes):
    return client.post(f"/api/attachments?name={name}", content=content)


# ---------------- pièces jointes ----------------


def test_attachment_is_sent_to_the_model_and_stored(env):
    client, calls = env
    up = _upload(client, "notes.txt", b"Le code secret est 4242.")
    assert up.status_code == 200 and up.json()["name"] == "notes.txt"
    r = _chat(client, "Que dit ce fichier ?", attachment_ids=[up.json()["id"]])
    assert r.status_code == 200
    sent = calls[0]["user_message"]
    assert "Que dit ce fichier ?" in sent and "4242" in sent and "DONNÉES" in sent
    # l'interface ne reçoit pas le texte du fichier, seulement son nom
    ui_msg = r.json()["conversation"]["messages"][0]
    assert ui_msg["content"] == "Que dit ce fichier ?" and ui_msg["attachments"][0]["name"] == "notes.txt"
    assert "text" not in ui_msg["attachments"][0]
    # mais la discussion enregistrée le garde pour les tours suivants
    import storage

    stored = storage.get_conversations()[0]["messages"][0]
    assert "4242" in stored["attachments"][0]["text"]
    _chat(client, "Et ensuite ?", conversation_id=r.json()["conversation"]["id"])
    assert any("4242" in attachments.model_text(m) for m in calls[1]["history"])  # visible dans l'historique
    import agent

    trimmed = agent._trim_history(calls[1]["history"], 24000)
    assert "4242" in trimmed[0]["content"] and "Que dit ce fichier ?" in trimmed[0]["content"]


def test_attachment_only_message_and_errors(env):
    client, calls = env
    up = _upload(client, "a.md", b"# Titre\n\ncontenu")
    assert _chat(client, "", attachment_ids=[up.json()["id"]]).status_code == 200
    assert "Résume" in calls[0]["user_message"]
    assert _upload(client, "photo.png", b"\x89PNG....").status_code == 400
    assert _upload(client, "vide.txt", b"").status_code == 400
    assert _chat(client, "x", attachment_ids=["inconnu"]).status_code == 400  # expirée
    assert _chat(client, "").status_code == 400


def test_attachment_budget_is_shared_and_truncated(isolated_storage):
    attachments._PENDING.clear()
    a = attachments.save_upload("a.txt", ("mot " * 5000).encode())
    b = attachments.save_upload("b.txt", ("lot " * 5000).encode())
    taken = attachments.take([a["id"], b["id"]], 4000)
    assert all(t["truncated"] and t["chars"] <= 2000 for t in taken)
    assert "extrait tronqué" in attachments.compose("question", taken)
    assert attachments.total_budget_chars(4096) < 7000 and attachments.total_budget_chars(None) == 30000


def test_pending_attachments_expire(isolated_storage, monkeypatch):
    attachments._PENDING.clear()
    info = attachments.save_upload("a.txt", b"bonjour")
    monkeypatch.setattr(attachments, "PENDING_TTL_SECONDS", -1)
    with pytest.raises(attachments.AttachmentError, match="expiré"):
        attachments.take([info["id"]], 1000)


def test_doc_reader_formats():
    assert doc_reader.extract_bytes("héllo".encode("cp1252"), ".txt")[0][1] == "héllo"
    assert "Titre" in doc_reader.extract_bytes(b"<html><script>x()</script><h1>Titre</h1></html>", ".html")[0][1]
    with pytest.raises(doc_reader.DocReadError, match="images"):
        doc_reader.extract_bytes(b"x", ".png")
    with pytest.raises(doc_reader.DocReadError, match="non pris en charge"):
        doc_reader.extract_bytes(b"x", ".exe")


# ---------------- régénérer / modifier ----------------


def test_regenerate_replaces_last_answer_with_same_question(env):
    client, calls = env
    conv_id = _chat(client, "Question 1").json()["conversation"]["id"]
    _chat(client, "Question 2", conversation_id=conv_id)
    r = client.post("/api/chat", json={"conversation_id": conv_id, "regenerate": True, "use_agent": False})
    assert r.status_code == 200
    msgs = r.json()["conversation"]["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]
    assert msgs[-1]["content"] == "réponse 3" and msgs[-2]["content"] == "Question 2"
    assert calls[2]["user_message"] == "Question 2" and len(calls[2]["history"]) == 2  # historique sans Q2/R2


def test_regenerate_refused_when_nothing_to_redo(env):
    client, _ = env
    conv_id = client.post("/api/conversations").json()["conversation"]["id"]
    r = client.post("/api/chat", json={"conversation_id": conv_id, "regenerate": True})
    assert r.status_code == 400


def test_edit_message_truncates_what_follows(env):
    client, calls = env
    conv_id = _chat(client, "Première question").json()["conversation"]["id"]
    _chat(client, "Deuxième question", conversation_id=conv_id)
    r = _chat(client, "Première question corrigée", conversation_id=conv_id, edit_index=0)
    assert r.status_code == 200
    msgs = r.json()["conversation"]["messages"]
    assert [m["content"] for m in msgs] == ["Première question corrigée", "réponse 3"]
    assert calls[2]["history"] == []
    # un message d'assistant ou un index invalide ne se modifie pas
    assert _chat(client, "x", conversation_id=conv_id, edit_index=1).status_code == 400
    assert _chat(client, "x", conversation_id=conv_id, edit_index=9).status_code == 400
    assert _chat(client, " ", conversation_id=conv_id, edit_index=0).status_code == 400


def test_edit_keeps_original_attachments(env):
    client, calls = env
    up = _upload(client, "doc.txt", b"contenu important")
    conv_id = _chat(client, "Lis ça", attachment_ids=[up.json()["id"]]).json()["conversation"]["id"]
    r = _chat(client, "Résume ça", conversation_id=conv_id, edit_index=0)
    assert "contenu important" in calls[1]["user_message"]
    assert r.json()["conversation"]["messages"][0]["attachments"][0]["name"] == "doc.txt"
    import storage

    files = list((storage.DATA_DIR / "attachments").glob("*.txt"))
    assert len(files) == 1 and files[0].read_text(encoding="utf-8") == "contenu important"


# ---------------- profils ----------------


def test_profiles_lifecycle_and_prompt(env):
    client, calls = env
    state = client.get("/api/state").json()
    ids = [p["id"] for p in state["profiles"]]
    assert "default" in ids and "translator" in ids and state["config"]["active_profile_id"] == "default"

    assert client.post("/api/config", json={"active_profile_id": "translator"}).status_code == 200
    _chat(client, "Hello")
    assert "Traducteur" in calls[-1]["system_prompt"] and "traducteur professionnel" in calls[-1]["system_prompt"]

    created = client.post("/api/profiles", json={"name": "Pirate", "prompt": "Parle comme un pirate."}).json()
    pirate = next(p for p in created["profiles"] if p["name"] == "Pirate")
    assert pirate["builtin"] is False
    client.post("/api/config", json={"active_profile_id": pirate["id"]})
    _chat(client, "Salut")
    assert "pirate" in calls[-1]["system_prompt"]

    deleted = client.delete(f"/api/profiles/{pirate['id']}").json()
    assert deleted["config"]["active_profile_id"] == "default"
    _chat(client, "Re")
    assert "pirate" not in calls[-1]["system_prompt"]


def test_profile_validation(env):
    client, _ = env
    assert client.post("/api/profiles", json={"name": " ", "prompt": "x"}).status_code == 400
    assert client.post("/api/config", json={"active_profile_id": "nope"}).status_code == 400
    assert client.delete("/api/profiles/translator").status_code == 404  # profil fourni
