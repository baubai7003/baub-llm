"""Smoke tests of the HTTP API (demo provider, temporary storage)."""

from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

if not (Path(__file__).resolve().parent.parent / "static").is_dir():
    pytest.skip("dossier static/ absent (copie partielle du projet)", allow_module_level=True)


@pytest.fixture()
def client(isolated_storage, monkeypatch):
    import app as app_module

    static = isolated_storage / "static"
    static.mkdir()
    (static / "index.html").write_text("<html></html>", encoding="utf-8")
    monkeypatch.setattr(app_module, "STATIC_DIR", static)
    with TestClient(app_module.app, base_url="http://127.0.0.1:8000") as c:
        yield c


def test_state_and_chat_demo(client):
    state = client.get("/api/state").json()
    assert state["config"]["active_model_id"] == "demo-local"
    r = client.post("/api/chat", json={"message": "bonjour", "use_agent": False})
    assert r.status_code == 200 and "Mode Démo" in r.json()["reply"]


def test_foreign_host_and_origin_are_rejected(client):
    assert client.get("/api/state", headers={"Host": "evil.example"}).status_code == 403
    r = client.post("/api/chat", json={"message": "x"}, headers={"Origin": "https://evil.example"})
    assert r.status_code == 403


def test_export_conversation(client):
    client.post("/api/chat", json={"message": "bonjour", "use_agent": False})
    conv = client.get("/api/state").json()["conversations"][0]
    md = client.get(f"/api/conversations/{conv['id']}/export")
    assert md.status_code == 200 and "bonjour" in md.text
    assert client.get(f"/api/conversations/{conv['id']}/export?format=json").json()["id"] == conv["id"]


def test_plugin_creation_cannot_inject_code(client, isolated_storage):
    evil = 'x"""\nimport os; os.system("calc")\n"""'
    r = client.post("/api/plugins/create", json={"id": "evil", "name": evil, "tool_name": "t", "description": evil})
    assert r.status_code == 200
    source = (isolated_storage / "plugins" / "evil.py").read_text(encoding="utf-8")
    compile(source, "evil.py", "exec")
    plugin = next(p for p in r.json()["plugins"] if p["id"] == "evil")
    assert plugin["error"] is None


def test_usage_stats_endpoint_records_chat_and_resets(client):
    assert client.get("/api/usage/stats").json()["totals"]["requests"] == 0
    r = client.post("/api/chat", json={"message": "bonjour", "use_agent": False})
    assert r.status_code == 200 and r.json()["usage"]["total_tokens"] > 0
    with client.stream("POST", "/api/chat/stream", json={"message": "encore", "use_agent": False}) as resp:
        body = "".join(resp.iter_text())
    assert '"type": "done"' in body
    stats = client.get("/api/usage/stats").json()
    assert stats["totals"]["requests"] == 2 and stats["by_model"][0]["model_id"] == "demo-local"
    assert stats["by_model"][0]["prompt_tokens"] > 0 and stats["by_day"]
    reset = client.delete("/api/usage/stats").json()
    assert reset["totals"]["requests"] == 0


def test_confirm_endpoint_unknown_id(client):
    r = client.post("/api/chat/confirm", json={"id": "inconnu", "approved": True})
    assert r.status_code == 404


def test_api_key_is_masked_and_never_leaked(client, isolated_storage):
    import json
    import sys

    r = client.post(
        "/api/models",
        json={"name": "Serveur", "provider": "openai_compatible", "model_name": "m", "api_key": "sk-office-secret"},
    )
    assert r.status_code == 200
    model = r.json()["model"]
    assert model["api_key"] == "" and model["has_api_key"] is True and "office" not in model["api_key_masked"]
    assert "sk-office-secret" not in json.dumps(r.json())
    assert "sk-office-secret" not in json.dumps(client.get("/api/state").json())
    raw = (isolated_storage / "data" / "models.json").read_text(encoding="utf-8")
    if sys.platform == "win32":
        assert "sk-office-secret" not in raw
    # modifier le modèle sans ressaisir la clé la conserve (et reste chiffrée sur disque)
    r2 = client.post("/api/models", json={"id": model["id"], "name": "Serveur 2", "provider": "openai_compatible", "model_name": "m"})
    assert r2.json()["model"]["has_api_key"] is True
    import storage

    assert next(m for m in storage.get_models() if m["id"] == model["id"])["api_key"] == "sk-office-secret"


def test_memory_api_and_prompt_injection(client, monkeypatch):
    import app as app_module

    r = client.post("/api/memory", json={"text": "Je préfère les réponses courtes."})
    assert r.status_code == 200 and r.json()["created"] is True
    assert client.post("/api/memory", json={"text": "je préfère les réponses courtes"}).json()["created"] is False
    assert client.post("/api/memory", json={"text": "  "}).status_code == 400
    item_id = client.get("/api/memory").json()["items"][0]["id"]

    captured = {}

    async def fake_run(**kwargs):
        captured.update(kwargs)
        return {"reply": "ok", "steps": [], "usage": None}

    monkeypatch.setattr(app_module, "run_agent_chat", fake_run)
    client.post("/api/chat", json={"message": "bonjour", "use_agent": False})
    assert "réponses courtes" in captured["system_prompt"]

    client.post("/api/config", json={"memory_enabled": False})
    client.post("/api/chat", json={"message": "bonjour", "use_agent": False})
    assert "réponses courtes" not in captured["system_prompt"]

    assert client.delete(f"/api/memory/{item_id}").status_code == 200
    assert client.delete(f"/api/memory/{item_id}").status_code == 404


def test_config_update_only_reloads_plugins_when_the_enabled_list_changes(client, monkeypatch):
    import app as app_module

    calls = []
    real_reload = app_module.plugin_manager.reload
    monkeypatch.setattr(app_module.plugin_manager, "reload", lambda: calls.append(1) or real_reload())

    # réglage sans rapport avec les plugins : aucun rechargement
    assert client.post("/api/config", json={"temperature": 0.4}).status_code == 200
    assert calls == []
    # même liste (réordonnée avec un doublon) : aucun rechargement
    current = client.get("/api/state").json()["config"].get("enabled_plugins", [])
    same = list(reversed(current)) + current[:1]
    assert client.post("/api/config", json={"enabled_plugins": same}).status_code == 200
    assert calls == []
    # la liste change : un seul rechargement, doublons retirés
    r = client.post("/api/config", json={"enabled_plugins": ["calculator", "calculator"]})
    assert r.status_code == 200 and len(calls) == 1
    assert r.json()["config"]["enabled_plugins"] == ["calculator"]
    assert client.post("/api/config", json={"enabled_plugins": ["calculator"]}).status_code == 200
    assert len(calls) == 1


def test_system_info_and_local_compat_check(client, isolated_storage, monkeypatch):
    from test_model_compat import _system, make_gguf

    import app as app_module

    info = client.get("/api/system/info")
    assert info.status_code == 200
    assert {"ram_total_bytes", "disk_free_bytes", "llama_cpp_version", "gguf_ready"} <= info.json().keys()

    (isolated_storage / "models_locaux" / "modele.gguf").write_bytes(make_gguf(arch="llama"))
    monkeypatch.setattr(app_module.model_compat, "get_system_info", lambda: _system())

    r = client.post("/api/models/compat", json={"local_file": "modele.gguf"})
    assert r.status_code == 200
    body = r.json()
    assert body["level"] == "ok" and body["model"]["filename"] == "modele.gguf"
    assert "architecture llama" in body["model"]["summary"]

    assert client.post("/api/models/compat", json={}).status_code == 400
    assert client.post("/api/models/compat", json={"local_file": "../secret.gguf"}).status_code == 400
    assert client.post("/api/models/compat", json={"local_file": "absent.gguf"}).status_code == 400


def test_inspect_endpoint_adds_system_and_quick_compat(client, monkeypatch):
    from test_model_compat import GIB, _system

    import app as app_module

    async def fake_inspect(url: str):
        return {
            "kind": "repo",
            "files": [
                {"name": "gros.gguf", "size_bytes": 30 * GIB, "download_url": "https://huggingface.co/a/b/resolve/main/gros.gguf"},
                {"name": "README.md", "size_bytes": 1200},
            ],
        }

    monkeypatch.setattr(app_module, "inspect_model_source", fake_inspect)
    monkeypatch.setattr(app_module.model_compat, "get_system_info", lambda: _system())

    r = client.get("/api/models/inspect", params={"url": "https://huggingface.co/a/b"})
    assert r.status_code == 200
    body = r.json()
    assert body["system"]["llama_cpp_version"] == "0.3.38"
    assert body["files"][0]["quick_compat"]["level"] == "bad"
    assert body["files"][1]["quick_compat"]["level"] == "ok"


def test_local_files_manager_enriches_and_deletes(client, isolated_storage, monkeypatch):
    from test_model_compat import _system

    import app as app_module
    import storage

    root = isolated_storage / "models_locaux"
    root.mkdir(parents=True, exist_ok=True)
    (root / "modele.gguf").write_bytes(b"0" * 16)
    models = storage.get_models()
    models.append(
        {
            "id": "local_gguf-test",
            "name": "Modele local",
            "provider": "local_gguf",
            "location": "local",
            "base_url": "",
            "model_name": "modele.gguf",
            "api_key": "",
            "description": "",
        }
    )
    storage.save_models(models)
    monkeypatch.setattr(app_module.model_compat, "get_system_info", lambda: _system())

    entry = client.get("/api/models/downloads").json()["local_files"][0]
    assert entry["filename"] == "modele.gguf"
    assert entry["quick_compat"]["level"] == "ok"
    assert entry["configured_model"] == {"id": "local_gguf-test", "name": "Modele local"}
    assert entry["in_use"] is False

    state_entry = client.get("/api/state").json()["local_files"][0]
    assert state_entry["configured_model"]["name"] == "Modele local"

    deleted = client.delete("/api/models/local-files/modele.gguf")
    assert deleted.status_code == 200 and deleted.json()["local_files"] == []
    assert not (root / "modele.gguf").exists()


def test_delete_locked_local_file_returns_explicit_error(client, isolated_storage, monkeypatch):
    import app as app_module

    root = isolated_storage / "models_locaux"
    root.mkdir(parents=True, exist_ok=True)
    (root / "charge.gguf").write_bytes(b"x")

    def locked(name: str):
        raise app_module.DownloadError(
            "Impossible de supprimer le fichier : il est utilisé par un modèle chargé en mémoire."
        )

    monkeypatch.setattr(app_module, "delete_local_model_file", locked)
    r = client.delete("/api/models/local-files/charge.gguf")
    assert r.status_code == 400 and "chargé en mémoire" in r.json()["detail"]
    assert (root / "charge.gguf").exists()
