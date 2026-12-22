"""Tests for variants/branches, compare mode, tool permissions, action journal, auto backups and exports."""

import asyncio
import json
import shutil
import textwrap
import zipfile
from pathlib import Path

import pytest

import agent
import attachments
import backup
import journal
import memory_store
import plugin_manager as pm
import storage

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

if not (Path(__file__).resolve().parent.parent / "static").is_dir():
    pytest.skip("dossier static/ absent (copie partielle du projet)", allow_module_level=True)

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def client(isolated_storage, monkeypatch):
    import app as app_module

    static = isolated_storage / "static"
    static.mkdir()
    (static / "index.html").write_text("<html></html>", encoding="utf-8")
    monkeypatch.setattr(app_module, "STATIC_DIR", static)
    attachments._PENDING.clear()
    with TestClient(app_module.app, base_url="http://127.0.0.1:8000") as c:
        yield c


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


@pytest.fixture()
def compare_env(isolated_storage, monkeypatch):
    import app as app_module

    static = isolated_storage / "static"
    static.mkdir()
    (static / "index.html").write_text("<html></html>", encoding="utf-8")
    monkeypatch.setattr(app_module, "STATIC_DIR", static)
    calls = []

    async def fake_stream(**kwargs):
        calls.append(kwargs)
        model_cfg = kwargs["model_cfg"]
        reply = f"Réponse de {model_cfg.get('name')}"
        yield {"type": "token", "content": reply[:8]}
        yield {"type": "step_start", "tool": "add_note", "arguments": {"title": "x"}}
        step = {"step": 1, "tool": "add_note", "arguments": {"title": "x"}, "status": "ok", "result": "Note ajoutée"}
        yield {"type": "step", "step": step}
        yield {"type": "token", "content": reply[8:]}
        yield {
            "type": "done",
            "reply": reply,
            "steps": [step],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "calls": 1,
                "elapsed_seconds": 0.2,
                "exact": True,
            },
        }

    monkeypatch.setattr(app_module, "run_agent_stream", fake_stream)
    attachments._PENDING.clear()
    with TestClient(app_module.app, base_url="http://127.0.0.1:8000") as c:
        yield c, calls


@pytest.fixture()
def loaded_builtin_plugins(isolated_storage):
    old_plugins, old_tools = dict(pm.plugin_manager.plugins), dict(pm.plugin_manager.tools)
    storage.PLUGINS_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("files_local.py", "notes_tasks.py", "memory_tools.py"):
        shutil.copy(ROOT / "plugins" / name, storage.PLUGINS_DIR / name)
    cfg = storage.get_config()
    cfg["enabled_plugins"] = ["files_local", "notes_tasks", "memory_tools"]
    cfg["confirm_dangerous_tools"] = False
    cfg["plugin_permissions"] = {}
    cfg["tool_permissions"] = {}
    storage.save_config(cfg)
    pm.plugin_manager.reload()
    try:
        yield
    finally:
        pm.plugin_manager.plugins = old_plugins
        pm.plugin_manager.tools = old_tools


def _chat(client, message, **extra):
    return client.post("/api/chat", json={"message": message, "use_agent": False, **extra})


def _upload(client, name, content: bytes):
    return client.post(f"/api/attachments?name={name}", content=content)


def _sse_events(text: str) -> list[dict]:
    events = []
    for line in text.splitlines():
        if line.startswith("data: "):
            events.append(json.loads(line[6:]))
    return events


def _stub_agent_replies(monkeypatch, replies):
    queue = list(replies)

    async def fake_chat(cfg, messages, temperature=0.7):
        return queue.pop(0)

    async def fake_stream(cfg, messages, temperature=0.7):
        text = queue.pop(0)
        for i in range(0, len(text), 10):
            yield text[i : i + 10]

    monkeypatch.setattr(agent, "chat_with_model", fake_chat)
    monkeypatch.setattr(agent, "stream_chat_with_model", fake_stream)


# ---------------- variantes et branches ----------------


def test_regenerate_keeps_variants_and_switches(env):
    client, calls = env
    conv_id = _chat(client, "Question 1").json()["conversation"]["id"]
    r = client.post("/api/chat", json={"conversation_id": conv_id, "regenerate": True, "use_agent": False})
    assert r.status_code == 200
    msgs = r.json()["conversation"]["messages"]
    assert len(msgs) == 2 and msgs[1]["content"] == "réponse 2"
    assert [v["content"] for v in msgs[1]["variants"]] == ["réponse 1", "réponse 2"]
    assert msgs[1]["active_variant"] == 1 and msgs[1]["model_name"] == "Mode Démo (Hors-ligne)"
    assert calls[1]["user_message"] == "Question 1" and len(calls[1]["history"]) == 0

    r = client.patch(f"/api/conversations/{conv_id}/messages/1/variant", json={"variant_index": 0})
    assert r.status_code == 200
    msg = r.json()["conversation"]["messages"][1]
    assert msg["content"] == "réponse 1" and msg["active_variant"] == 0 and len(msg["variants"]) == 2
    stored = storage.get_conversations()[0]["messages"][1]
    assert stored["content"] == "réponse 1" and stored["active_variant"] == 0
    # l'ancien contenu et ses métadonnées sont conservés dans les variantes
    assert stored["variants"][1]["content"] == "réponse 2" and stored["variants"][1]["model_name"]

    assert (
        client.patch(f"/api/conversations/{conv_id}/messages/1/variant", json={"variant_index": 5}).status_code == 400
    )
    assert (
        client.patch(f"/api/conversations/{conv_id}/messages/9/variant", json={"variant_index": 0}).status_code == 404
    )
    assert (
        client.patch("/api/conversations/inconnu/messages/0/variant", json={"variant_index": 0}).status_code == 404
    )


def test_edit_creates_branches_and_switch_restores_former_history(env):
    client, calls = env
    conv_id = _chat(client, "Q1").json()["conversation"]["id"]
    _chat(client, "Q2", conversation_id=conv_id)
    r = _chat(client, "Q1 bis", conversation_id=conv_id, edit_index=0)
    assert r.status_code == 200
    msgs = r.json()["conversation"]["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    user = msgs[0]
    assert user["content"] == "Q1 bis" and user["active_branch"] == 1 and len(user["branches"]) == 2
    assert user["branches"][0]["content"] == "Q1"
    assert user["branches"][0]["response"]["content"] == "réponse 1"
    assert user["branches"][1]["response"]["content"] == "réponse 3"
    assert calls[2]["user_message"] == "Q1 bis" and calls[2]["history"] == []

    # revenir sur l'ancienne branche restaure sa question et sa réponse
    r = client.patch(f"/api/conversations/{conv_id}/messages/0/variant", json={"variant_index": 0})
    assert r.status_code == 200
    msgs = r.json()["conversation"]["messages"]
    assert [m["content"] for m in msgs] == ["Q1", "réponse 1"]
    assert msgs[0]["active_branch"] == 0 and len(msgs[0]["branches"]) == 2
    assert msgs[0]["branches"][1]["content"] == "Q1 bis"
    assert msgs[0]["branches"][1]["response"]["content"] == "réponse 3"

    # et revenir sur la branche modifiée
    r = client.patch(f"/api/conversations/{conv_id}/messages/0/variant", json={"variant_index": 1})
    assert [m["content"] for m in r.json()["conversation"]["messages"]] == ["Q1 bis", "réponse 3"]

    assert (
        client.patch(f"/api/conversations/{conv_id}/messages/0/variant", json={"variant_index": 9}).status_code == 400
    )
    # une réponse d'assistant n'a qu'une variante ici : elle ne peut pas basculer vers un index invalide
    assert (
        client.patch(f"/api/conversations/{conv_id}/messages/1/variant", json={"variant_index": 0}).status_code == 200
    )
    assert (
        client.patch(f"/api/conversations/{conv_id}/messages/1/variant", json={"variant_index": 4}).status_code == 400
    )


def test_edit_branch_attachments_are_externalized_and_kept(env):
    client, calls = env
    up = _upload(client, "doc.txt", b"secret 4242")
    conv_id = _chat(client, "Lis ça", attachment_ids=[up.json()["id"]]).json()["conversation"]["id"]
    r = _chat(client, "Résume le fichier", conversation_id=conv_id, edit_index=0)
    assert r.status_code == 200
    # le fichier sur disque ne contient pas le texte des pièces jointes (externalisé)
    stored = storage.read_json(storage.CONVERSATIONS_FILE, [])[0]["messages"][0]
    assert len(stored["branches"]) == 2
    for branch in stored["branches"]:
        att = branch["attachments"][0]
        assert att["name"] == "doc.txt" and "text" not in att and "data" not in att
        assert branch["response"]["role"] == "assistant"
    assert len(list((storage.DATA_DIR / "attachments").glob("*.txt"))) == 1
    public = r.json()["conversation"]["messages"][0]
    assert public["attachments"][0]["name"] == "doc.txt" and "text" not in public["attachments"][0]
    assert all("text" not in b["attachments"][0] for b in public["branches"])

    r = client.patch(f"/api/conversations/{conv_id}/messages/0/variant", json={"variant_index": 0})
    assert r.status_code == 200
    assert r.json()["conversation"]["messages"][0]["content"] == "Lis ça"
    assert r.json()["conversation"]["messages"][0]["attachments"][0]["name"] == "doc.txt"
    _chat(client, "Et ensuite ?", conversation_id=conv_id)
    assert "secret 4242" in calls[-1]["history"][0]["content"] or any(
        "secret 4242" in attachments.model_text(m) for m in calls[-1]["history"]
    )
    # même une pièce jointe référencée uniquement dans une branche n'est pas supprimée
    attachments.prune_unreferenced(storage.get_conversations())
    assert len(list((storage.DATA_DIR / "attachments").glob("*.txt"))) == 1


# ---------------- permissions par outil ----------------


PLUGIN_WITH_UNDO = """
    PLUGIN_INFO = {"id": "p5", "name": "Test", "description": "d", "version": "1.0.0"}
    def hello(args):
        return "salut " + str(args.get("n"))
    def snap(args):
        return {"n": args.get("n")}
    def undo(s):
        return "annulé"
    TOOLS = [{"name": "hello", "description": "dit salut", "dangerous": True,
              "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]},
              "handler": hello, "snapshot": snap, "undo": undo}]
"""


def test_tool_permission_precedence_and_plugin_listing(isolated_storage):
    storage.PLUGINS_DIR.mkdir(parents=True, exist_ok=True)
    (storage.PLUGINS_DIR / "p5.py").write_text(textwrap.dedent(PLUGIN_WITH_UNDO), encoding="utf-8")
    cfg = storage.get_config()
    cfg["enabled_plugins"] = ["p5"]
    cfg["confirm_dangerous_tools"] = True
    cfg["plugin_permissions"] = {}
    cfg["tool_permissions"] = {}
    storage.save_config(cfg)
    manager = pm.PluginManager()
    manager.reload()
    assert pm.effective_tool_permission("hello", "p5") == "ask"

    cfg["plugin_permissions"] = {"p5": "allow"}
    storage.save_config(cfg)
    assert pm.effective_tool_permission("hello", "p5") == "allow"

    cfg["tool_permissions"] = {"hello": "block"}
    storage.save_config(cfg)
    assert pm.effective_tool_permission("hello", "p5") == "block"
    tool = manager.list_plugins()[0]["tools"][0]
    assert tool["configured"] == "block" and tool["permission"] == "block"
    assert tool["dangerous"] is True and tool["undoable"] is True
    assert manager.get_enabled_tools() == []
    out = asyncio.run(manager.execute_tool_async("hello", {"n": 1}))
    assert "hello" in out and "bloqué" in out

    # un outil explicitement autorisé passe avant un plugin bloqué
    cfg["plugin_permissions"] = {"p5": "block"}
    cfg["tool_permissions"] = {"hello": "allow"}
    storage.save_config(cfg)
    assert pm.effective_tool_permission("hello", "p5") == "allow"
    assert [t.name for t in manager.get_enabled_tools()] == ["hello"]
    assert asyncio.run(manager.execute_tool_async("hello", {"n": 3})) == "salut 3"
    tool = manager.list_plugins()[0]["tools"][0]
    assert tool["configured"] == "allow" and tool["permission"] == "allow"

    # sans réglage explicite, on retombe sur le plugin puis le global
    cfg["tool_permissions"] = {}
    storage.save_config(cfg)
    assert pm.effective_tool_permission("hello", "p5") == "block"
    assert "plugin" in asyncio.run(manager.execute_tool_async("hello", {"n": 1}))


def test_tool_permissions_config_endpoint_and_listing(client, isolated_storage):
    storage.PLUGINS_DIR.mkdir(parents=True, exist_ok=True)
    (storage.PLUGINS_DIR / "tools_demo.py").write_text(
        textwrap.dedent(PLUGIN_WITH_UNDO).replace('"p5"', '"tools_demo"'), encoding="utf-8"
    )
    assert client.post("/api/config", json={"enabled_plugins": ["tools_demo"]}).status_code == 200
    r = client.post("/api/config", json={"tool_permissions": {"hello": "block"}})
    assert r.status_code == 200 and r.json()["config"]["tool_permissions"] == {"hello": "block"}
    plugins = {p["id"]: p for p in r.json()["plugins"]}
    tool = plugins["tools_demo"]["tools"][0]
    assert tool["configured"] == "block" and tool["permission"] == "block"
    assert client.post("/api/config", json={"tool_permissions": {"hello": "invalid"}}).status_code == 422

    # un autre réglage ne doit pas effacer les permissions d'outils
    assert client.post("/api/config", json={"temperature": 0.2}).status_code == 200
    assert client.get("/api/state").json()["config"]["tool_permissions"] == {"hello": "block"}

    r = client.post(
        "/api/config",
        json={"plugin_permissions": {"tools_demo": "block"}, "tool_permissions": {"hello": "allow"}},
    )
    plugins = {p["id"]: p for p in r.json()["plugins"]}
    tool = plugins["tools_demo"]["tools"][0]
    assert tool["configured"] == "allow" and tool["permission"] == "allow"

    r = client.post("/api/config", json={"tool_permissions": {}})
    plugins = {p["id"]: p for p in r.json()["plugins"]}
    tool = plugins["tools_demo"]["tools"][0]
    assert tool["configured"] == "" and tool["permission"] == "block"


class _FakeManager:
    def __init__(self, tool):
        self.tool = tool
        self.calls = []

    def get_enabled_tools(self):
        return [self.tool]

    async def execute_tool_async(self, name, args):
        self.calls.append((name, args))
        return "résultat-bidon"


def _dangerous_agent(monkeypatch, replies):
    _stub_agent_replies(monkeypatch, replies)
    manager = _FakeManager(
        pm.LoadedTool("t", "danger", "outil sensible", {"type": "object", "properties": {}}, lambda a: "ok", dangerous=True)
    )
    monkeypatch.setattr(agent, "plugin_manager", manager)
    agent.broker.always_allowed.clear()
    return manager


async def _stream_events(**kwargs):
    return [e async for e in agent.run_agent_stream({}, [], "salut", "", **kwargs)]


DANGEROUS_CALL = '<tool_call>{"name": "danger", "arguments": {"x": 1}}</tool_call>'


def test_agent_tool_block_overrides_plugin_allow_and_journals(isolated_storage, monkeypatch):
    manager = _dangerous_agent(monkeypatch, [DANGEROUS_CALL, "Compris."])
    events = asyncio.run(
        _stream_events(
            confirm_dangerous=True,
            plugin_permissions={"t": "allow"},
            tool_permissions={"danger": "block"},
            conversation_id="conv-block",
        )
    )
    assert manager.calls == [] and not any(e["type"] == "confirm" for e in events)
    step = next(e for e in events if e["type"] == "step")["step"]
    assert step["status"] == "refused" and "bloqué" in step["result"]
    entries = journal.list_entries()
    assert len(entries) == 1
    entry = entries[0]
    assert entry["tool"] == "danger" and entry["status"] == "blocked"
    assert entry["conversation_id"] == "conv-block" and entry["undoable"] is False


def test_agent_tool_allow_overrides_plugin_block(isolated_storage, monkeypatch):
    manager = _dangerous_agent(monkeypatch, [DANGEROUS_CALL, "Fait."])
    events = asyncio.run(
        _stream_events(
            confirm_dangerous=True,
            plugin_permissions={"t": "block"},
            tool_permissions={"danger": "allow"},
            conversation_id="conv-allow",
        )
    )
    assert not any(e["type"] == "confirm" for e in events)
    assert manager.calls == [("danger", {"x": 1})]
    step = next(e for e in events if e["type"] == "step")["step"]
    assert step["status"] == "ok"
    entry = journal.list_entries()[0]
    assert entry["status"] == "ok" and entry["undoable"] is False
    assert not any(e["type"] == "confirm" for e in events)


def test_agent_tool_ask_overrides_plugin_allow(isolated_storage, monkeypatch):
    manager = _dangerous_agent(monkeypatch, [DANGEROUS_CALL, "Fait."])

    async def run():
        events = []
        async for e in agent.run_agent_stream(
            {},
            [],
            "salut",
            "",
            confirm_dangerous=False,
            plugin_permissions={"t": "allow"},
            tool_permissions={"danger": "ask"},
        ):
            events.append(e)
            if e["type"] == "confirm":
                assert agent.broker.resolve(e["id"], True, False)
        return events

    events = asyncio.run(run())
    assert any(e["type"] == "confirm" for e in events)
    assert manager.calls == [("danger", {"x": 1})]
    assert journal.list_entries() == []  # pas de conversation_id : pas de trace


# ---------------- journal des actions et annulation ----------------


def test_journal_public_view_truncation_and_limit(isolated_storage):
    for i in range(journal.MAX_ENTRIES + 5):
        result = "x" * (journal.MAX_RESULT_CHARS + 50) if i == 0 else "ok"
        journal.record(
            tool="t",
            plugin_id="p",
            arguments={"i": i},
            result=result,
            status="ok",
            conversation_id="c",
            undoable=True,
            snapshot={"secret": i},
        )
    entries = journal.list_entries()
    assert len(entries) == journal.MAX_ENTRIES
    assert entries[0]["arguments"]["i"] == journal.MAX_ENTRIES + 4
    assert entries[-1]["arguments"]["i"] == 5
    assert all("_snapshot" not in e for e in entries)

    first_id = entries[0]["id"]
    private = journal.find_entry(first_id, include_private=True)
    assert private is not None and private["_snapshot"] == {"secret": journal.MAX_ENTRIES + 4}
    assert journal.find_entry(first_id)["undoable"] is True
    updated = journal.mark_undone(first_id, "rétabli")
    assert updated["undone"] is True and updated["undo_result"] == "rétabli" and "_snapshot" not in updated
    assert journal.find_entry(first_id, include_private=True)["undone"] is True

    journal.record(tool="big", plugin_id=None, arguments=None, result="y" * 5000, status="ok")
    assert len(journal.list_entries()[0]["result"]) == journal.MAX_RESULT_CHARS


def test_journal_clear_and_non_undoable_endpoint(client):
    journal.record(tool="calculator", plugin_id="calculator", arguments={"expression": "1+1"}, result="2", status="ok")
    listing = client.get("/api/journal").json()
    assert listing["max_entries"] == journal.MAX_ENTRIES and len(listing["entries"]) == 1
    entry_id = listing["entries"][0]["id"]
    assert client.post(f"/api/journal/{entry_id}/undo").status_code == 400
    assert client.post("/api/journal/inconnu/undo").status_code == 404
    cleared = client.delete("/api/journal")
    assert cleared.status_code == 200 and cleared.json()["entries"] == []
    assert client.get("/api/journal").json()["entries"] == []


def test_journal_undo_restores_created_and_modified_files(client, loaded_builtin_plugins, monkeypatch):
    _stub_agent_replies(
        monkeypatch,
        [
            '<tool_call>{"name": "write_local_file", "arguments": {"path": "notes/a.txt", "content": "v1"}}</tool_call>',
            "Fichier écrit.",
        ],
    )
    result = asyncio.run(
        agent.run_agent_chat(
            {},
            [],
            "Écris le fichier",
            "",
            use_agent=True,
            confirm_dangerous=False,
            tool_permissions={"write_local_file": "allow"},
            conversation_id="conv-journal",
        )
    )
    assert result["reply"] == "Fichier écrit."
    target = storage.AGENT_WORKSPACE_DIR / "notes" / "a.txt"
    assert target.read_text(encoding="utf-8") == "v1"

    entries = client.get("/api/journal").json()["entries"]
    assert len(entries) == 1
    entry = entries[0]
    assert entry["tool"] == "write_local_file" and entry["plugin_id"] == "files_local"
    assert entry["status"] == "ok" and entry["undoable"] is True and entry["undone"] is False
    assert entry["conversation_id"] == "conv-journal" and "_snapshot" not in entry
    raw = (storage.DATA_DIR / "agent_journal.json").read_text(encoding="utf-8")
    assert "_snapshot" in raw

    r = client.post(f"/api/journal/{entry['id']}/undo")
    assert r.status_code == 200
    body = r.json()
    assert body["entry"]["undone"] is True and "Création annulée" in body["result"]
    assert body["entries"][0]["undone"] is True
    assert not target.exists()
    assert client.post(f"/api/journal/{entry['id']}/undo").status_code == 409

    # modifier un fichier existant puis annuler restaure son ancien contenu
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("ancien", encoding="utf-8")
    _stub_agent_replies(
        monkeypatch,
        [
            '<tool_call>{"name": "write_local_file", "arguments": {"path": "notes/a.txt", "content": "nouveau"}}</tool_call>',
            "Modifié.",
        ],
    )
    asyncio.run(
        agent.run_agent_chat(
            {},
            [],
            "Modifie le fichier",
            "",
            use_agent=True,
            confirm_dangerous=False,
            tool_permissions={"write_local_file": "allow"},
            conversation_id="conv-journal",
        )
    )
    assert target.read_text(encoding="utf-8") == "nouveau"
    entries = client.get("/api/journal").json()["entries"]
    assert len(entries) == 2 and entries[0]["undone"] is False
    assert client.post(f"/api/journal/{entries[0]['id']}/undo").status_code == 200
    assert target.read_text(encoding="utf-8") == "ancien"


def test_journal_undo_restores_notes_and_memory(client, loaded_builtin_plugins, monkeypatch):
    _stub_agent_replies(
        monkeypatch,
        [
            '<tool_call>{"name": "add_note", "arguments": {"title": "Courses", "content": "Pain"}}</tool_call>',
            "Note ajoutée.",
        ],
    )
    asyncio.run(
        agent.run_agent_chat(
            {},
            [],
            "Ajoute une note",
            "",
            use_agent=True,
            confirm_dangerous=False,
            conversation_id="conv-notes",
        )
    )
    notes = storage.read_json(storage.DATA_DIR / "notes.json", [])
    assert len(notes) == 1 and notes[0]["title"] == "Courses"
    entry = client.get("/api/journal").json()["entries"][0]
    assert entry["tool"] == "add_note" and entry["undoable"] is True
    r = client.post(f"/api/journal/{entry['id']}/undo")
    assert r.status_code == 200
    assert storage.read_json(storage.DATA_DIR / "notes.json", []) == []

    _stub_agent_replies(
        monkeypatch,
        [
            '<tool_call>{"name": "remember", "arguments": {"text": "J\'aime le thé vert"}}</tool_call>',
            "Retenu.",
        ],
    )
    asyncio.run(
        agent.run_agent_chat(
            {},
            [],
            "Retiens que j'aime le thé vert",
            "",
            use_agent=True,
            confirm_dangerous=False,
            tool_permissions={"remember": "allow"},
            conversation_id="conv-memory",
        )
    )
    items = memory_store.list_items()
    assert len(items) == 1 and "thé vert" in items[0]["text"]
    entry = client.get("/api/journal").json()["entries"][0]
    assert entry["tool"] == "remember" and entry["undoable"] is True
    assert client.post(f"/api/journal/{entry['id']}/undo").status_code == 200
    assert memory_store.list_items() == []


# ---------------- comparaison de modèles ----------------


def test_compare_streams_two_models_in_parallel(compare_env):
    client, calls = compare_env
    r = client.post(
        "/api/compare/stream",
        json={
            "message": "Explique la photosynthèse",
            "model_a_id": "demo-local",
            "model_b_id": "server-openai-template",
            "run_id": "cmp-ok",
        },
    )
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = _sse_events(r.text)
    init = events[0]
    assert init["type"] == "init" and init["run_id"] == "cmp-ok"
    assert init["models"]["a"] == {"id": "demo-local", "name": "Mode Démo (Hors-ligne)"}
    assert init["models"]["b"]["id"] == "server-openai-template"
    assert events[-1]["type"] == "finished" and events[-1]["run_id"] == "cmp-ok"
    assert sum(1 for e in events if e["type"] == "slot_end") == 2
    assert {e["slot"] for e in events if e["type"] == "step"} == {"a", "b"}
    assert {e["slot"] for e in events if e["type"] == "step_start"} == {"a", "b"}

    for slot, expected in (("a", "Mode Démo (Hors-ligne)"), ("b", "Serveur Distant (API OpenAI-compatible)")):
        tokens = "".join(e["content"] for e in events if e["type"] == "token" and e["slot"] == slot)
        assert tokens == f"Réponse de {expected}"
        done = next(e for e in events if e["type"] == "done" and e["slot"] == slot)
        assert done["content"] == f"Réponse de {expected}"
        assert done["model_id"] == ("demo-local" if slot == "a" else "server-openai-template")
        assert done["model_name"] == expected
        assert done["steps"][0]["tool"] == "add_note" and done["usage"]["prompt_tokens"] == 10

    assert len(calls) == 2
    assert {c["model_cfg"]["id"] for c in calls} == {"demo-local", "server-openai-template"}
    assert all(c["conversation_id"] is None for c in calls)
    assert all(c["user_message"] == "Explique la photosynthèse" for c in calls)
    usage = storage.get_usage_entries()
    assert len(usage) == 2 and {u["model_id"] for u in usage} == {"demo-local", "server-openai-template"}
    assert "cmp-ok" not in __import__("app")._ACTIVE_RUNS


def test_compare_error_in_one_slot_does_not_break_the_other(compare_env, monkeypatch):
    import app as app_module
    import providers

    async def partial_stream(**kwargs):
        if kwargs["model_cfg"]["id"] == "server-openai-template":
            raise providers.ProviderError("panne simulée")
        yield {"type": "token", "content": "OK"}
        yield {"type": "done", "reply": "OK", "steps": [], "usage": None}

    monkeypatch.setattr(app_module, "run_agent_stream", partial_stream)
    r = compare_env[0].post(
        "/api/compare/stream",
        json={"message": "test", "model_a_id": "demo-local", "model_b_id": "server-openai-template"},
    )
    assert r.status_code == 200
    events = _sse_events(r.text)
    errors = [e for e in events if e["type"] == "error"]
    assert len(errors) == 1 and errors[0]["slot"] == "b" and "panne simulée" in errors[0]["detail"]
    done = next(e for e in events if e["type"] == "done")
    assert done["slot"] == "a" and done["content"] == "OK"
    assert sorted(e["slot"] for e in events if e["type"] == "slot_end") == ["a", "b"]
    assert events[-1]["type"] == "finished"


def test_compare_forwards_confirm_events_with_slot(compare_env, monkeypatch):
    import app as app_module

    async def confirming_stream(**kwargs):
        yield {"type": "confirm", "id": "cid", "tool": "danger", "description": "sensible", "arguments": {"x": 1}}
        yield {"type": "done", "reply": "fini", "steps": [], "usage": None}

    monkeypatch.setattr(app_module, "run_agent_stream", confirming_stream)
    r = compare_env[0].post(
        "/api/compare/stream",
        json={"message": "test", "model_a_id": "demo-local", "model_b_id": "server-openai-template"},
    )
    events = _sse_events(r.text)
    confirms = [e for e in events if e["type"] == "confirm"]
    assert sorted(e["slot"] for e in confirms) == ["a", "b"]
    assert all(e["tool"] == "danger" and e["id"] == "cid" for e in confirms)


def test_compare_stream_validations(compare_env):
    client, _ = compare_env
    post = lambda payload: client.post("/api/compare/stream", json=payload)  # noqa: E731
    assert post({"message": "  ", "model_a_id": "demo-local", "model_b_id": "server-openai-template"}).status_code == 400
    assert post({"message": "x", "model_a_id": "inconnu", "model_b_id": "server-openai-template"}).status_code == 404
    assert post({"message": "x", "model_a_id": "demo-local", "model_b_id": "inconnu"}).status_code == 404
    assert post({"message": "x", "model_a_id": "demo-local", "model_b_id": "demo-local"}).status_code == 400
    assert (
        post({"message": "x", "model_a_id": "demo-local", "model_b_id": "server-openai-template", "conversation_id": "nope"})
        .status_code
        == 404
    )

    storage.save_models(
        [{"id": "only", "name": "Seul", "provider": "mock", "location": "local", "model_name": "x", "base_url": ""}]
    )
    cfg = storage.get_config()
    cfg["active_model_id"] = "only"
    storage.save_config(cfg)
    r = post({"message": "x"})
    assert r.status_code == 400 and "second modèle" in r.json()["detail"]


def test_compare_keep_creates_and_appends_conversations(compare_env):
    client, _ = compare_env
    long_message = ("Question " + "très longue " * 6).strip()
    r = client.post(
        "/api/compare/keep",
        json={
            "message": long_message,
            "model_id": "demo-local",
            "reply": "Réponse conservée",
            "steps": [{"step": 1, "tool": "t", "arguments": {}, "status": "ok", "result": "ok"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 4},
        },
    )
    assert r.status_code == 200
    payload = r.json()
    conv = payload["conversation"]
    msgs = conv["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[0]["content"] == long_message and "created_at" in msgs[0]
    assert msgs[1]["content"] == "Réponse conservée" and msgs[1]["model_name"] == "Mode Démo (Hors-ligne)"
    assert msgs[1]["steps"][0]["tool"] == "t" and msgs[1]["usage"]["prompt_tokens"] == 3
    assert conv["title"] == long_message[:42] + "..."
    assert payload["conversations"][0]["id"] == conv["id"]

    # une discussion vide "Nouvelle discussion" prend le titre du message conservé
    created = client.post("/api/conversations").json()["conversation"]
    r = client.post(
        "/api/compare/keep",
        json={
            "conversation_id": created["id"],
            "message": "Deuxième question",
            "model_name": "Modèle X",
            "reply": "Deuxième réponse",
        },
    )
    conv2 = r.json()["conversation"]
    assert conv2["title"] == "Deuxième question"
    assert [m["role"] for m in conv2["messages"]] == ["user", "assistant"]
    assert conv2["messages"][1]["model_name"] == "Modèle X"

    # ajout à une discussion existante
    r = client.post(
        "/api/compare/keep",
        json={"conversation_id": conv["id"], "message": "Suite", "model_id": "demo-local", "reply": "OK"},
    )
    msgs = r.json()["conversation"]["messages"]
    assert len(msgs) == 4 and msgs[-2]["content"] == "Suite" and msgs[-1]["content"] == "OK"

    assert client.post("/api/compare/keep", json={"message": "", "reply": "x"}).status_code == 400
    assert client.post("/api/compare/keep", json={"message": "q", "reply": "   "}).status_code == 400


def test_compare_stream_cancellation_cleans_children(compare_env, monkeypatch):
    import app as app_module

    stopped = []

    async def slow_stream(**kwargs):
        try:
            yield {"type": "token", "content": "début"}
            await asyncio.sleep(10)
        finally:
            stopped.append(kwargs["model_cfg"]["id"])

    monkeypatch.setattr(app_module, "run_agent_stream", slow_stream)
    models = {m["id"]: m for m in storage.get_models()}
    model_a, model_b = models["demo-local"], models["server-openai-template"]
    req = app_module.CompareRequest(message="long", run_id="cmp-cancel")

    async def scenario():
        async for _ in app_module._compare_stream_events(storage.get_config(), model_a, model_b, [], req, None):
            pass

    async def runner():
        task = asyncio.create_task(scenario())
        for _ in range(200):
            if "cmp-cancel" in app_module._ACTIVE_RUNS:
                break
            await asyncio.sleep(0.01)
        assert "cmp-cancel" in app_module._ACTIVE_RUNS
        await asyncio.sleep(0.05)
        assert app_module._cancel_active_runs(run_id="cmp-cancel") == ["cmp-cancel"]
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(runner())
    assert sorted(stopped) == sorted([model_a["id"], model_b["id"]])
    assert "cmp-cancel" not in app_module._ACTIVE_RUNS
    assert storage.get_usage_entries() == []


# ---------------- sauvegarde automatique ----------------


def test_auto_backup_fresh_install_only_stamps_version(isolated_storage):
    assert backup.ensure_version_backup("1.9.0", had_data=False) is None
    assert storage.get_config()["last_run_version"] == "1.9.0"
    folder = backup.backups_dir()
    assert not folder.exists() or not any(folder.iterdir())
    assert backup.ensure_version_backup("1.9.0", had_data=False) is None


def test_auto_backup_on_version_change_and_existing_data(isolated_storage):
    storage.save_config({**storage.get_config(), "last_run_version": ""})
    storage.save_conversations([{"id": "c1", "title": "Test", "messages": []}])
    journal.record(tool="t", plugin_id="p", arguments={"a": 1}, result="r", status="ok", conversation_id="c1")
    info = backup.ensure_version_backup("1.9.0", had_data=True)
    assert info is not None and info["reason"] == "auto_update"
    path = backup.backup_file_path(info["filename"])
    assert path is not None
    with zipfile.ZipFile(path) as zf:
        meta = json.loads(zf.read("backup_meta.json"))
        assert meta["reason"] == "auto_update"
        assert "agent_journal.json" in zf.namelist()
        assert json.loads(zf.read("agent_journal.json"))[0]["tool"] == "t"
        assert json.loads(zf.read("conversations.json"))[0]["id"] == "c1"
    assert storage.get_config()["last_run_version"] == "1.9.0"
    assert backup.ensure_version_backup("1.9.0", had_data=True) is None

    info2 = backup.ensure_version_backup("2.0.0", had_data=True)
    assert info2 is not None and info2["reason"] == "auto_update" and info2["filename"] != info["filename"]
    assert storage.get_config()["last_run_version"] == "2.0.0"
    assert backup.ensure_version_backup("2.0.0", had_data=True) is None


def test_restore_marks_safety_copy_and_restores_journal(isolated_storage):
    storage.save_config({**storage.get_config(), "temperature": 0.2})
    storage.save_conversations([{"id": "ancien", "title": "Ancien", "messages": []}])
    journal.record(tool="add_note", plugin_id="notes_tasks", arguments={"title": "A"}, result="ok", status="ok")
    raw = backup.backup_file_path(backup.export_backup()["filename"]).read_bytes()

    storage.save_config({**storage.get_config(), "temperature": 1.1})
    journal.clear_entries()
    assert journal.list_entries() == []
    result = backup.restore_backup(raw)
    assert journal.list_entries()[0]["tool"] == "add_note"
    safety = backup.backup_file_path(result["safety_backup"])
    assert safety is not None
    with zipfile.ZipFile(safety) as zf:
        meta = json.loads(zf.read("backup_meta.json"))
        assert meta["reason"] == "pre_restore"
        assert json.loads(zf.read("config.json"))["temperature"] == 1.1
        assert json.loads(zf.read("agent_journal.json")) == []


# ---------------- exports enrichis ----------------


def _export_conversation():
    return {
        "id": "conv-export-1",
        "title": "Test <script>alert('x')</script>",
        "created_at": "2026-12-20T10:00:00",
        "pinned": True,
        "archived": False,
        "messages": [
            {
                "role": "user",
                "content": "Bonjour <b>monde</b>",
                "created_at": "2026-12-20T10:00:01",
                "attachments": [{"id": "abc123def456", "name": "doc<1>.txt", "kind": "text"}],
                "branches": [
                    {
                        "content": "Ancienne branche",
                        "attachments": [{"name": "old.txt", "kind": "text"}],
                        "response": {
                            "role": "assistant",
                            "content": "Ancienne réponse",
                            "model_name": "Modèle Old",
                            "steps": [],
                        },
                    },
                    {
                        "content": "Bonjour <b>monde</b>",
                        "attachments": [{"id": "abc123def456", "name": "doc<1>.txt", "kind": "text"}],
                        "response": None,
                    },
                ],
                "active_branch": 1,
            },
            {
                "role": "assistant",
                "content": "Réponse **forte** <img src=x onerror=alert(1)>",
                "model_name": "Mode Démo (Hors-ligne)",
                "created_at": "2026-12-20T10:00:02",
                "usage": {"prompt_tokens": 12, "completion_tokens": 34},
                "steps": [
                    {
                        "step": 1,
                        "tool": "add_note",
                        "arguments": {"title": "<x>"},
                        "status": "ok",
                        "result": "ok <script>",
                    }
                ],
                "variants": [
                    {"content": "Variante zero", "steps": [], "model_name": "Modèle V0"},
                    {
                        "content": "Réponse **forte** <img src=x onerror=alert(1)>",
                        "steps": [
                            {
                                "step": 1,
                                "tool": "add_note",
                                "arguments": {"title": "<x>"},
                                "status": "ok",
                                "result": "ok <script>",
                            }
                        ],
                        "model_name": "Mode Démo (Hors-ligne)",
                    },
                ],
                "active_variant": 1,
            },
        ],
    }


def test_export_markdown_is_rich_and_downloaded(client):
    storage.save_conversations([_export_conversation()])
    r = client.get("/api/conversations/conv-export-1/export")
    assert r.status_code == 200
    assert "text/markdown" in r.headers["content-type"]
    disposition = r.headers["content-disposition"]
    assert disposition.startswith("attachment;") and ".md" in disposition and "conv-export-1" in disposition
    text = r.text
    assert "# Test <script>alert('x')</script>" in text
    assert "Exportée le" in text and "Messages** : 2" in text
    assert "Modèles utilisés" in text and "Mode Démo (Hors-ligne)" in text
    assert "Statut** : épinglée" in text
    assert "Bonjour <b>monde</b>" in text and "Réponse **forte**" in text
    assert "Consommation : prompt_tokens=12, completion_tokens=34" in text
    assert "Pièce jointe : doc<1>.txt" in text
    assert "Actions de l'agent (1)" in text and "add_note" in text and "Arguments :" in text
    assert "Autres branches (1)" in text and "Ancienne branche" in text and "Ancienne réponse" in text
    assert "Autres variantes (1)" in text and "Variante zero" in text and "Modèle V0" in text


def test_export_html_escapes_and_print_mode(client):
    storage.save_conversations([_export_conversation()])
    url = "/api/conversations/conv-export-1/export"
    r = client.get(f"{url}?format=html&inline=1")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert r.headers["cache-control"] == "no-store"
    assert "content-disposition" not in r.headers
    body = r.text
    assert "<script>alert" not in body and "&lt;script&gt;alert" in body
    assert "<img src=x" not in body and "&lt;img src=x onerror=alert(1)&gt;" in body
    assert "<b>monde</b>" not in body and "&lt;b&gt;monde&lt;/b&gt;" in body
    assert "&lt;x&gt;" in body
    assert "Autres branches (1)" in body and "Ancienne réponse" in body
    assert "Autres variantes (1)" in body and "Variante zero" in body
    assert "Imprimer / Enregistrer en PDF" in body
    assert "window.addEventListener('load'" not in body

    printed = client.get(f"{url}?format=html&inline=1&print=1")
    assert "window.addEventListener('load'" in printed.text

    downloaded = client.get(f"{url}?format=html")
    assert downloaded.headers["content-disposition"].startswith("attachment;")
    assert ".html" in downloaded.headers["content-disposition"]

    as_json = client.get(f"{url}?format=json")
    assert as_json.status_code == 200 and as_json.json()["id"] == "conv-export-1"
    assert ".json" in as_json.headers["content-disposition"]
    assert client.get("/api/conversations/inconnu/export").status_code == 404
