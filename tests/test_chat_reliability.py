import asyncio
import json
from pathlib import Path

import pytest

import storage
from providers import ProviderError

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
    with TestClient(app_module.app, base_url="http://127.0.0.1:8000") as c:
        yield c, app_module


def _sse_events(text: str) -> list[dict]:
    return [json.loads(line[5:]) for line in text.splitlines() if line.startswith("data:")]


def _install_stream(app_module, monkeypatch, on_start=None, tokens=("Bonjour",), reply="Bonjour", steps=()):
    async def fake_stream(**kwargs):
        if on_start:
            on_start(kwargs)
        for step in steps:
            yield {"type": "step", "step": step}
        for tok in tokens:
            yield {"type": "token", "content": tok}
        yield {"type": "done", "reply": reply, "steps": list(steps), "usage": None}

    monkeypatch.setattr(app_module, "run_agent_stream", fake_stream)


# ---------------- concurrence pendant le streaming ----------------


def test_stream_keeps_rename_and_new_conversation_made_while_waiting(env, monkeypatch):
    client, app_module = env
    seen = {}

    def on_start(_kwargs):
        convs = storage.get_conversations()
        assert len(convs) == 1
        seen["id"] = convs[0]["id"]
        convs[0]["title"] = "Titre modifié"
        storage.save_conversations(convs)
        storage.create_conversation("Discussion créée pendant la génération")

    _install_stream(app_module, monkeypatch, on_start=on_start, tokens=["Bon", "jour"], reply="Bonjour")
    r = client.post("/api/chat/stream", json={"message": "salut", "use_agent": False})
    assert r.status_code == 200
    events = _sse_events(r.text)
    assert [e["type"] for e in events] == ["init", "token", "token", "done"]
    assert events[0]["conversation_id"] == seen["id"]

    conversations = storage.get_conversations()
    assert len(conversations) == 2
    created = next(c for c in conversations if c["title"] == "Discussion créée pendant la génération")
    assert created["messages"] == []
    saved = next(c for c in conversations if c["id"] == seen["id"])
    assert saved["title"] == "Titre modifié"
    assert [m["role"] for m in saved["messages"]] == ["user", "assistant"]
    assert saved["messages"][-1]["content"] == "Bonjour"
    assert "interrupted" not in saved["messages"][-1]
    done = events[-1]
    assert done["conversation"]["id"] == seen["id"] and done["conversation"]["title"] == "Titre modifié"


def test_stream_does_not_resurrect_conversation_deleted_meanwhile(env, monkeypatch):
    client, app_module = env
    deleted = {}

    def on_start(_kwargs):
        convs = storage.get_conversations()
        deleted["id"] = convs[0]["id"]
        storage.create_conversation("Nouvelle discussion")
        storage.save_conversations([c for c in storage.get_conversations() if c["id"] != deleted["id"]])

    _install_stream(app_module, monkeypatch, on_start=on_start, tokens=["Coucou"], reply="Coucou")
    r = client.post("/api/chat/stream", json={"message": "salut", "use_agent": False})
    assert r.status_code == 200
    done = _sse_events(r.text)[-1]
    assert done["type"] == "done" and done["conversation"] is None
    ids = [c["id"] for c in storage.get_conversations()]
    assert deleted["id"] not in ids and len(ids) == 1


def test_non_stream_reply_keeps_changes_made_during_generation(env, monkeypatch):
    client, app_module = env

    async def fake_run(**kwargs):
        convs = storage.get_conversations()
        convs[0]["title"] = "Renommée"
        storage.save_conversations(convs)
        storage.create_conversation("Autre")
        return {"reply": "ok", "steps": [], "usage": None}

    monkeypatch.setattr(app_module, "run_agent_chat", fake_run)
    r = client.post("/api/chat", json={"message": "salut", "use_agent": False})
    assert r.status_code == 200
    convs = storage.get_conversations()
    assert sorted(c["title"] for c in convs) == ["Autre", "Renommée"]
    assert r.json()["conversation"]["title"] == "Renommée"
    assert r.json()["conversation"]["messages"][-1]["content"] == "ok"


# ---------------- échec du fournisseur : l'historique reste intact ----------------


def test_regenerate_failure_keeps_the_previous_answer(env, monkeypatch):
    client, app_module = env
    conv_id = client.post("/api/chat", json={"message": "Q1", "use_agent": False}).json()["conversation"]["id"]
    before = storage.get_conversations()[0]["messages"]
    assert [m["role"] for m in before] == ["user", "assistant"]

    async def boom(**kwargs):
        raise ProviderError("modèle indisponible")

    monkeypatch.setattr(app_module, "run_agent_chat", boom)
    r = client.post("/api/chat", json={"conversation_id": conv_id, "regenerate": True, "use_agent": False})
    assert r.status_code == 502 and "indisponible" in r.json()["detail"]
    assert storage.get_conversations()[0]["messages"] == before


def test_edit_failure_keeps_the_conversation_intact(env, monkeypatch):
    client, app_module = env
    conv_id = client.post("/api/chat", json={"message": "Q1", "use_agent": False}).json()["conversation"]["id"]
    client.post("/api/chat", json={"message": "Q2", "conversation_id": conv_id, "use_agent": False})
    before = storage.get_conversations()[0]["messages"]
    assert [m["role"] for m in before] == ["user", "assistant", "user", "assistant"]

    async def boom(**kwargs):
        raise ProviderError("panne réseau")

    monkeypatch.setattr(app_module, "run_agent_chat", boom)
    r = client.post(
        "/api/chat",
        json={"conversation_id": conv_id, "message": "Q1 corrigée", "edit_index": 0, "use_agent": False},
    )
    assert r.status_code == 502
    assert storage.get_conversations()[0]["messages"] == before


def test_stream_regenerate_failure_keeps_the_previous_answer(env, monkeypatch):
    client, app_module = env
    conv_id = client.post("/api/chat", json={"message": "Q1", "use_agent": False}).json()["conversation"]["id"]
    before = storage.get_conversations()[0]["messages"]

    async def broken_stream(**kwargs):
        yield {"type": "token", "content": "Début"}
        raise ProviderError("coupure")

    monkeypatch.setattr(app_module, "run_agent_stream", broken_stream)
    r = client.post("/api/chat/stream", json={"conversation_id": conv_id, "regenerate": True, "use_agent": False})
    assert r.status_code == 200
    events = _sse_events(r.text)
    assert events[-1] == {"type": "error", "detail": "coupure"}
    assert storage.get_conversations()[0]["messages"] == before


# ---------------- étapes de l'agent : step_start transmis en direct ----------------


def test_stream_forwards_step_start_and_persists_step_status(env, monkeypatch):
    client, app_module = env
    step = {"step": 1, "tool": "calculator", "arguments": {"expression": "2+2"}, "status": "ok", "result": "4"}

    async def fake_stream(**kwargs):
        yield {"type": "step_start", "tool": "calculator", "arguments": {"expression": "2+2"}}
        yield {"type": "step", "step": step}
        yield {"type": "token", "content": "4"}
        yield {"type": "done", "reply": "4", "steps": [step], "usage": None}

    monkeypatch.setattr(app_module, "run_agent_stream", fake_stream)
    r = client.post("/api/chat/stream", json={"message": "calcule 2+2", "use_agent": True})
    assert r.status_code == 200
    events = _sse_events(r.text)
    assert [e["type"] for e in events] == ["init", "step_start", "step", "token", "done"]
    assert events[1]["tool"] == "calculator" and events[1]["arguments"] == {"expression": "2+2"}
    stored = storage.get_conversations()[0]
    assert stored["messages"][-1]["steps"] == [step]


# ---------------- arrêt en cours de génération : réponse partielle sauvegardée ----------------


def test_interrupted_stream_persists_partial_reply(env, monkeypatch):
    _client, app_module = env
    step = {"step": 1, "tool": "calculator", "arguments": {"expression": "1+1"}, "result": "2"}

    async def fake_stream(**kwargs):
        yield {"type": "step", "step": step}
        yield {"type": "token", "content": "Bonjour "}
        yield {"type": "token", "content": "le monde"}
        yield {"type": "done", "reply": "Bonjour le monde", "steps": [step], "usage": None}

    monkeypatch.setattr(app_module, "run_agent_stream", fake_stream)
    req = app_module.ChatRequest(message="salut", use_agent=False)

    async def scenario():
        prepared = await app_module._prepare_chat_context(req)
        gen = app_module._chat_stream_events(prepared, req)
        chunks = [await gen.__anext__() for _ in range(3)]  # init, step, premier token
        await gen.aclose()  # simule la déconnexion / le bouton Arrêter
        return chunks

    events = [_sse_events(chunk)[0] for chunk in asyncio.run(scenario())]
    assert [e["type"] for e in events] == ["init", "step", "token"]

    stored = next(c for c in storage.get_conversations() if c["id"] == events[0]["conversation_id"])
    assert [m["role"] for m in stored["messages"]] == ["user", "assistant"]
    partial = stored["messages"][-1]
    assert partial["content"] == "Bonjour "
    assert partial["steps"] == [step]
    assert partial["interrupted"] is True


def test_interrupted_stream_without_any_output_saves_nothing(env, monkeypatch):
    _client, app_module = env

    async def fake_stream(**kwargs):
        yield {"type": "token", "content": "jamais lu"}
        yield {"type": "done", "reply": "jamais lu", "steps": [], "usage": None}

    monkeypatch.setattr(app_module, "run_agent_stream", fake_stream)
    req = app_module.ChatRequest(message="salut", use_agent=False)

    async def scenario():
        prepared = await app_module._prepare_chat_context(req)
        gen = app_module._chat_stream_events(prepared, req)
        await gen.__anext__()  # init seulement
        await gen.aclose()

    asyncio.run(scenario())
    stored = storage.get_conversations()[0]
    assert [m["role"] for m in stored["messages"]] == ["user"]
