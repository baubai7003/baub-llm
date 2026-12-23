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
    body = info.json()
    assert {"ram_total_bytes", "disk_free_bytes", "llama_cpp_version", "gguf_ready"} <= body.keys()
    assert {"gpus", "gpu_offload_supported"} <= body.keys()
    assert isinstance(body["gpus"], list) and isinstance(body["gpu_offload_supported"], bool)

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


def test_config_accepts_gguf_gpu_layers(client):
    import storage

    assert storage.DEFAULT_CONFIG["gguf_gpu_layers"] == -1
    r = client.post("/api/config", json={"gguf_gpu_layers": 12})
    assert r.status_code == 200 and r.json()["config"]["gguf_gpu_layers"] == 12
    r = client.post("/api/config", json={"gguf_gpu_layers": -1})
    assert r.status_code == 200 and r.json()["config"]["gguf_gpu_layers"] == -1
    assert client.post("/api/config", json={"gguf_gpu_layers": 1000}).status_code == 422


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
    from test_model_compat import _system, make_gguf

    import app as app_module
    import storage

    root = isolated_storage / "models_locaux"
    root.mkdir(parents=True, exist_ok=True)
    (root / "modele.gguf").write_bytes(make_gguf(arch="llama"))
    mtp = make_gguf(
        arch="qwen4exp",
        tensor_types=(30, 0),
        names=("blk.40.nextn.hc_head_up.weight", "output.weight"),
        block_count=41,
    )
    (root / "mtp-modele.gguf").write_bytes(mtp)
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

    files = {f["filename"]: f for f in client.get("/api/models/downloads").json()["local_files"]}
    entry = files["modele.gguf"]
    assert entry["compat"]["level"] == "ok"
    assert "architecture llama" in entry["compat"]["summary"]
    assert entry["compat"]["issues"] == []
    assert entry["configured_model"] == {"id": "local_gguf-test", "name": "Modele local"}
    assert entry["in_use"] is False

    mtp_entry = files["mtp-modele.gguf"]
    assert mtp_entry["compat"]["level"] == "bad"
    assert any("Fichier incomplet" in issue for issue in mtp_entry["compat"]["issues"])
    assert mtp_entry["configured_model"] is None

    state_entry = next(f for f in client.get("/api/state").json()["local_files"] if f["filename"] == "modele.gguf")
    assert state_entry["configured_model"]["name"] == "Modele local"

    deleted = client.delete("/api/models/local-files/modele.gguf")
    assert deleted.status_code == 200
    assert [f["filename"] for f in deleted.json()["local_files"]] == ["mtp-modele.gguf"]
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


def test_backup_export_download_and_restore_endpoints(client):
    client.post("/api/chat", json={"message": "bonjour sauvegarde", "use_agent": False})
    exported = client.post("/api/backup/export")
    assert exported.status_code == 200
    info = exported.json()
    assert info["filename"].startswith("sauvegarde_baub_") and info["filename"].endswith(".zip")

    download = client.get(f"/api/backup/download/{info['filename']}")
    assert download.status_code == 200 and download.content[:2] == b"PK"
    assert client.get("/api/backup/download/inexistant.zip").status_code == 404

    client.post("/api/chat", json={"message": "message apres sauvegarde", "use_agent": False})
    restored = client.post(
        "/api/backup/restore", content=download.content, headers={"Content-Type": "application/zip"}
    )
    assert restored.status_code == 200
    body = restored.json()
    assert "conversations.json" in body["restored_files"]
    assert body["safety_backup"].endswith(".zip")
    conv = client.get("/api/state").json()["conversations"][0]
    assert "bonjour sauvegarde" in str(conv) and "message apres sauvegarde" not in str(conv)

    bad = client.post("/api/backup/restore", content=b"pas un zip", headers={"Content-Type": "application/zip"})
    assert bad.status_code == 400


def test_ollama_models_endpoint(client, monkeypatch):
    import app as app_module

    async def fake_list(base_url=""):
        fake_list.called_with = base_url
        return [
            {
                "name": "llama3.2:latest",
                "size_bytes": 123,
                "parameter_size": "3.2B",
                "quantization": "Q4_K_M",
            }
        ]

    monkeypatch.setattr(app_module, "list_ollama_models", fake_list)
    r = client.get("/api/ollama/models", params={"base_url": "http://localhost:11434"})
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True and body["models"][0]["name"] == "llama3.2:latest"
    assert fake_list.called_with == "http://localhost:11434" and "1 modèle" in body["message"]

    async def fake_empty(_base_url=""):
        return []

    monkeypatch.setattr(app_module, "list_ollama_models", fake_empty)
    body = client.get("/api/ollama/models").json()
    assert body["models"] == [] and "ollama pull" in body["message"]

    async def fake_invalid(_base_url=""):
        raise ValueError("URL Ollama invalide : ftp://x")

    monkeypatch.setattr(app_module, "list_ollama_models", fake_invalid)
    assert client.get("/api/ollama/models", params={"base_url": "ftp://x"}).status_code == 400

    async def fake_unreachable(_base_url=""):
        raise app_module.ProviderError("Impossible de joindre Ollama sur http://localhost:11434.")

    monkeypatch.setattr(app_module, "list_ollama_models", fake_unreachable)
    r = client.get("/api/ollama/models")
    assert r.status_code == 502 and "Impossible de joindre Ollama" in r.json()["detail"]


def test_startup_cleans_orphan_part_files(isolated_storage, monkeypatch):
    import app as app_module

    static = isolated_storage / "static"
    static.mkdir()
    (static / "index.html").write_text("<html></html>", encoding="utf-8")
    monkeypatch.setattr(app_module, "STATIC_DIR", static)
    root = isolated_storage / "models_locaux"
    root.mkdir(parents=True, exist_ok=True)
    (root / ".ancien.gguf.part").write_bytes(b"x")
    (root / ".ancien.gguf.1234abcd.part").write_bytes(b"x")
    (root / "garde.gguf").write_bytes(b"GGUF")

    with TestClient(app_module.app, base_url="http://127.0.0.1:8000"):
        assert not (root / ".ancien.gguf.part").exists()
        assert not (root / ".ancien.gguf.1234abcd.part").exists()
        assert (root / "garde.gguf").exists()


def test_startup_keeps_resumable_parts_and_api_lists_incomplete(isolated_storage, monkeypatch):
    import app as app_module
    import storage

    static = isolated_storage / "static"
    static.mkdir()
    (static / "index.html").write_text("<html></html>", encoding="utf-8")
    monkeypatch.setattr(app_module, "STATIC_DIR", static)
    root = isolated_storage / "models_locaux"
    root.mkdir(parents=True, exist_ok=True)
    (root / ".garde.gguf.part").write_bytes(b"abc")
    (root / ".orphelin.gguf.part").write_bytes(b"x")
    storage.write_json(
        storage.DATA_DIR / "downloads.json",
        [
            {
                "filename": "garde.gguf",
                "url": "https://huggingface.co/a/b/resolve/main/garde.gguf",
                "source": "huggingface",
                "auto_register": True,
                "total_bytes": 6,
            },
            {"filename": "disparu.gguf", "url": "https://huggingface.co/a/b/resolve/main/disparu.gguf"},
        ],
    )

    with TestClient(app_module.app, base_url="http://127.0.0.1:8000") as c:
        assert (root / ".garde.gguf.part").is_file()
        assert not (root / ".orphelin.gguf.part").exists()
        listed = c.get("/api/models/downloads").json()["incomplete"]
        assert [i["filename"] for i in listed] == ["garde.gguf"]
        assert listed[0]["size_bytes"] == 3 and listed[0]["progress"] == 50
        state_listed = c.get("/api/state").json()["incomplete_downloads"]
        assert [i["filename"] for i in state_listed] == ["garde.gguf"]

        r = c.delete("/api/models/incomplete-downloads/garde.gguf")
        assert r.status_code == 200 and r.json()["incomplete"] == []
        assert not (root / ".garde.gguf.part").exists()
        assert c.delete("/api/models/incomplete-downloads/garde.gguf").status_code == 404
        assert c.delete("/api/models/incomplete-downloads/%2Ecache.gguf").status_code == 400


def test_detect_models_endpoint_providers(client, monkeypatch):
    import app as app_module

    calls = {}

    async def fake_ollama(base_url=""):
        calls["ollama"] = base_url
        return [{"name": "llama3.2:latest", "size_bytes": 1, "parameter_size": "3.2B", "quantization": "Q4_K_M"}]

    async def fake_openai(base_url, api_key=""):
        calls["openai"] = (base_url, api_key)
        return [{"name": "qwen2.5-7b-instruct", "size_bytes": None, "parameter_size": "", "quantization": "", "owner": "vllm"}]

    monkeypatch.setattr(app_module, "list_ollama_models", fake_ollama)
    monkeypatch.setattr(app_module, "list_openai_models", fake_openai)

    r = client.post("/api/models/detect", json={"provider": "ollama", "base_url": "http://localhost:11434"})
    assert r.status_code == 200
    body = r.json()
    assert body["provider"] == "ollama" and body["models"][0]["name"] == "llama3.2:latest"
    assert "1 modèle" in body["message"] and calls["ollama"] == "http://localhost:11434"

    saved = client.post(
        "/api/models",
        json={
            "name": "LM Studio",
            "provider": "openai_compatible",
            "location": "local",
            "base_url": "http://localhost:1234",
            "model_name": "qwen2.5-7b-instruct",
            "api_key": "sk-local-secret",
        },
    ).json()["model"]
    r = client.post(
        "/api/models/detect",
        json={"id": saved["id"], "provider": "openai_compatible", "base_url": "http://localhost:1234", "api_key": ""},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["provider"] == "openai_compatible" and body["models"][0]["owner"] == "vllm"
    assert calls["openai"] == ("http://localhost:1234", "sk-local-secret")

    r = client.post(
        "/api/models/detect",
        json={"provider": "openai_compatible", "base_url": "http://localhost:1234", "api_key": "sk-new-key"},
    )
    assert calls["openai"] == ("http://localhost:1234", "sk-new-key")

    r = client.post("/api/models/detect", json={"provider": "mock"})
    assert r.status_code == 200 and r.json()["models"][0]["name"] == "demo-assistant"


def test_detect_models_endpoint_errors_and_empty(client, monkeypatch):
    import app as app_module

    async def fake_empty(base_url, api_key=""):
        return []

    monkeypatch.setattr(app_module, "list_openai_models", fake_empty)
    r = client.post("/api/models/detect", json={"provider": "openai_compatible", "base_url": "http://localhost:1234"})
    assert r.status_code == 200 and r.json()["models"] == []
    assert "Aucun modèle listé" in r.json()["message"]

    r = client.post("/api/models/detect", json={"provider": "local_gguf", "base_url": "x"})
    assert r.status_code == 400 and "GGUF" in r.json()["detail"]

    async def fake_invalid(base_url, api_key=""):
        raise ValueError("URL du serveur invalide : ftp://x")

    monkeypatch.setattr(app_module, "list_openai_models", fake_invalid)
    r = client.post("/api/models/detect", json={"provider": "openai_compatible", "base_url": "ftp://x"})
    assert r.status_code == 400

    async def fake_down(base_url, api_key=""):
        raise app_module.ProviderError("Le serveur a répondu HTTP 401 sur http://refus.test/v1.")

    monkeypatch.setattr(app_module, "list_openai_models", fake_down)
    r = client.post("/api/models/detect", json={"provider": "openai_compatible", "base_url": "http://refus.test"})
    assert r.status_code == 502 and "HTTP 401" in r.json()["detail"]


def test_auto_title_cleanup_helper():
    import app as app_module

    assert app_module._clean_generated_title('Titre : "Recette facile"\nExplication') == "Recette facile"
    assert app_module._clean_generated_title("  **Bonjour le monde**.  ") == "Bonjour le monde"
    long_title = app_module._clean_generated_title("mot " * 30)
    assert len(long_title) == 60 and long_title.endswith("...")
    assert app_module._clean_generated_title("   ") == ""
    assert app_module._is_auto_title("Nouvelle discussion", "x")
    assert app_module._is_auto_title("Bonjour", "Bonjour")
    assert not app_module._is_auto_title("Mon titre", "Bonjour")


def test_auto_title_conversation_renames_auto_titled_chat(client, monkeypatch):
    import app as app_module
    import storage

    conv = client.post("/api/conversations").json()["conversation"]
    r = client.post(
        "/api/chat",
        json={"conversation_id": conv["id"], "message": "Comment préparer un gâteau au chocolat ?", "use_agent": False},
    )
    assert r.status_code == 200
    assert r.json()["conversation"]["title"].startswith("Comment préparer")

    model = client.post(
        "/api/models",
        json={
            "name": "Serveur test",
            "provider": "openai_compatible",
            "location": "server",
            "base_url": "https://exemple.invalid/v1",
            "model_name": "m",
        },
    ).json()["model"]
    calls = {}

    async def fake_chat(model_cfg, messages, temperature=0.7):
        calls["model_id"] = model_cfg["id"]
        calls["messages"] = messages
        calls["temperature"] = temperature
        return 'Titre : "Gâteau au chocolat"\nExplication ignorée'

    monkeypatch.setattr(app_module, "chat_with_model", fake_chat)
    r = client.post(f"/api/conversations/{conv['id']}/auto-title", json={"model_id": model["id"]})
    assert r.status_code == 200
    assert r.json() == {"title": "Gâteau au chocolat", "changed": True}
    assert calls["model_id"] == model["id"] and calls["temperature"] == 0.2
    assert calls["messages"][-1]["content"] == "Comment préparer un gâteau au chocolat ?"
    stored = next(c for c in storage.get_conversations() if c["id"] == conv["id"])
    assert stored["title"] == "Gâteau au chocolat"

    calls.clear()
    r = client.post(f"/api/conversations/{conv['id']}/auto-title", json={"model_id": model["id"]})
    assert r.status_code == 200 and r.json() == {"title": "Gâteau au chocolat", "changed": False}
    assert calls == {}


def test_auto_title_conversation_keeps_manual_title_and_handles_errors(client, monkeypatch):
    import app as app_module

    conv = client.post("/api/conversations").json()["conversation"]
    client.post("/api/chat", json={"conversation_id": conv["id"], "message": "Bonjour", "use_agent": False})

    # Mode Démo : aucun titre généré, le titre provisoire reste.
    r = client.post(f"/api/conversations/{conv['id']}/auto-title", json={})
    assert r.status_code == 200 and r.json() == {"title": "Bonjour", "changed": False}

    client.patch(f"/api/conversations/{conv['id']}", json={"title": "Mon titre"})
    called = []

    async def fake_chat(model_cfg, messages, temperature=0.7):
        called.append(True)
        return "Autre titre"

    monkeypatch.setattr(app_module, "chat_with_model", fake_chat)
    r = client.post(f"/api/conversations/{conv['id']}/auto-title", json={})
    assert r.status_code == 200 and r.json() == {"title": "Mon titre", "changed": False}
    assert called == []

    conv2 = client.post("/api/conversations").json()["conversation"]
    client.post("/api/chat", json={"conversation_id": conv2["id"], "message": "Sujet", "use_agent": False})

    async def failing_chat(model_cfg, messages, temperature=0.7):
        raise app_module.ProviderError("Serveur indisponible")

    model = client.post(
        "/api/models",
        json={
            "name": "Serveur test",
            "provider": "openai_compatible",
            "location": "server",
            "base_url": "https://exemple.invalid/v1",
            "model_name": "m",
        },
    ).json()["model"]
    monkeypatch.setattr(app_module, "chat_with_model", failing_chat)
    r = client.post(f"/api/conversations/{conv2['id']}/auto-title", json={"model_id": model["id"]})
    assert r.status_code == 502 and "Serveur indisponible" in r.json()["detail"]

    conv3 = client.post("/api/conversations").json()["conversation"]
    assert client.post(f"/api/conversations/{conv3['id']}/auto-title", json={}).status_code == 400
    assert client.post("/api/conversations/inconnue/auto-title", json={}).status_code == 404


def test_update_check_endpoint_and_config_flag(client, monkeypatch):
    import app as app_module
    import update_check

    called = []

    async def fake_check(current_version):
        called.append(current_version)
        return {
            "current_version": current_version,
            "latest_version": "9.9.9",
            "update_available": True,
            "download_url": "https://github.com/baubai7003/baub-llm/releases/download/v9.9.9/BaubLLM-Setup-9.9.9.exe",
            "release_url": "https://github.com/baubai7003/baub-llm/releases/tag/v9.9.9",
            "error": "",
        }

    monkeypatch.setattr(update_check, "check_latest_release", fake_check)
    r = client.get("/api/update-check")
    assert r.status_code == 200
    data = r.json()
    assert called == [app_module.app.version]
    assert data["current_version"] == app_module.app.version
    assert data["update_available"] is True and data["latest_version"] == "9.9.9"

    assert client.get("/api/state").json()["config"]["check_updates"] is True
    r = client.post("/api/config", json={"check_updates": False})
    assert r.status_code == 200 and r.json()["config"]["check_updates"] is False
    assert client.get("/api/state").json()["config"]["check_updates"] is False


def test_appearance_config_defaults_and_updates(client):
    cfg = client.get("/api/state").json()["config"]
    assert cfg["theme"] == "light"
    assert cfg["theme_accent"] == "teal"
    assert cfg["theme_high_contrast"] is False
    assert cfg["theme_variant"] == "classic"
    assert cfg["ui_density"] == "comfortable"

    r = client.post(
        "/api/config",
        json={
            "theme": "system",
            "theme_accent": "blue",
            "theme_high_contrast": True,
            "theme_variant": "deep",
            "ui_density": "compact",
        },
    )
    assert r.status_code == 200
    saved = client.get("/api/state").json()["config"]
    assert saved["theme"] == "system"
    assert saved["theme_accent"] == "blue"
    assert saved["theme_high_contrast"] is True
    assert saved["theme_variant"] == "deep"
    assert saved["ui_density"] == "compact"

    assert client.post("/api/config", json={"theme": "neon"}).status_code == 422
    assert client.post("/api/config", json={"theme_accent": "pink"}).status_code == 422
    assert client.post("/api/config", json={"theme_variant": "fancy"}).status_code == 422
    assert client.post("/api/config", json={"ui_density": "tiny"}).status_code == 422


def test_conversation_pin_archive_and_rename(client):
    import storage

    conv = client.post("/api/conversations").json()["conversation"]
    assert conv["pinned"] is False and conv["archived"] is False
    cid = conv["id"]

    r = client.patch(f"/api/conversations/{cid}", json={"pinned": True})
    assert r.status_code == 200
    assert r.json()["conversation"]["pinned"] is True
    assert next(c for c in r.json()["conversations"] if c["id"] == cid)["pinned"] is True

    r = client.patch(f"/api/conversations/{cid}", json={"archived": True})
    assert r.status_code == 200
    updated = r.json()["conversation"]
    assert updated["archived"] is True and updated["pinned"] is True

    r = client.patch(f"/api/conversations/{cid}", json={"title": "  Mon titre  "})
    assert r.status_code == 200 and r.json()["conversation"]["title"] == "Mon titre"
    assert client.patch(f"/api/conversations/{cid}", json={"title": "  "}).status_code == 400
    assert client.patch(f"/api/conversations/{cid}", json={}).status_code == 400
    assert client.patch("/api/conversations/inconnue", json={"pinned": True}).status_code == 404

    stored = next(c for c in storage.get_conversations() if c["id"] == cid)
    assert stored["pinned"] is True and stored["archived"] is True and stored["title"] == "Mon titre"


def test_old_conversations_get_pin_archive_defaults(client):
    import json

    import storage

    storage.CONVERSATIONS_FILE.write_text(
        json.dumps([{"id": "ancienne", "title": "Ancienne", "messages": []}]), encoding="utf-8"
    )
    old = next(c for c in client.get("/api/state").json()["conversations"] if c["id"] == "ancienne")
    assert old["pinned"] is False and old["archived"] is False


def test_plugin_permissions_config_and_chat_kwargs(client, isolated_storage, monkeypatch):
    import app as app_module
    import storage

    storage.PLUGINS_DIR.mkdir(parents=True, exist_ok=True)
    for pid in ("calculator", "web_fetch"):
        (storage.PLUGINS_DIR / f"{pid}.py").write_text(
            f'PLUGIN_INFO = {{"id": "{pid}", "name": "{pid}"}}\nTOOLS = []\n', encoding="utf-8"
        )
    client.post("/api/plugins/reload")
    assert client.get("/api/state").json()["config"]["plugin_permissions"] == {}
    r = client.post("/api/config", json={"plugin_permissions": {"calculator": "allow", "web_fetch": "block"}})
    assert r.status_code == 200
    assert r.json()["config"]["plugin_permissions"] == {"calculator": "allow", "web_fetch": "block"}
    plugins = {p["id"]: p for p in r.json()["plugins"]}
    assert plugins["calculator"]["permission"] == "allow"
    assert plugins["web_fetch"]["permission"] == "block"
    assert client.post("/api/config", json={"plugin_permissions": {"calculator": "invalid"}}).status_code == 422

    captured = {}

    async def fake_run(**kwargs):
        captured.update(kwargs)
        return {"reply": "ok", "steps": [], "usage": None}

    monkeypatch.setattr(app_module, "run_agent_chat", fake_run)
    client.post("/api/chat", json={"message": "bonjour", "use_agent": False})
    assert captured["plugin_permissions"] == {"calculator": "allow", "web_fetch": "block"}


def test_cancel_endpoint_validation(client):
    assert client.post("/api/chat/cancel", json={}).status_code == 400
    r = client.post("/api/chat/cancel", json={"run_id": "inconnu"})
    assert r.status_code == 200 and r.json()["cancelled"] == 0


def test_cancel_running_stream_saves_partial_reply(client, monkeypatch):
    import asyncio
    import threading
    import time

    import app as app_module

    async def slow_stream(**kwargs):
        yield {"type": "token", "content": "Début de réponse"}
        await asyncio.sleep(10)
        yield {"type": "done", "reply": "Début de réponse", "steps": [], "usage": None}

    monkeypatch.setattr(app_module, "run_agent_stream", slow_stream)
    result = {}

    def consume():
        try:
            with client.stream(
                "POST", "/api/chat/stream", json={"message": "long", "use_agent": False, "run_id": "run-test"}
            ) as resp:
                result["body"] = "".join(resp.iter_text())
        except Exception as exc:  # noqa: BLE001 - la coupure du flux est attendue
            result["error"] = exc

    thread = threading.Thread(target=consume, daemon=True)
    thread.start()
    deadline = time.time() + 5
    while time.time() < deadline and "run-test" not in app_module._ACTIVE_RUNS:
        time.sleep(0.01)
    assert "run-test" in app_module._ACTIVE_RUNS
    time.sleep(0.1)

    r = client.post("/api/chat/cancel", json={"run_id": "run-test"})
    assert r.status_code == 200 and r.json()["cancelled"] == 1
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert "run-test" not in app_module._ACTIVE_RUNS

    conv = client.get("/api/state").json()["conversations"][0]
    last = conv["messages"][-1]
    assert last["role"] == "assistant"
    assert last["content"] == "Début de réponse"
    assert last["interrupted"] is True


def test_voice_defaults_and_config_validation(client):
    state = client.get("/api/state").json()
    assert state["config"]["voice_model"] == "small"
    assert state["config"]["voice_language"] == "fr"
    r = client.post("/api/config", json={"voice_model": "base", "voice_language": "en"})
    assert r.status_code == 200
    assert r.json()["config"]["voice_model"] == "base"
    assert r.json()["config"]["voice_language"] == "en"
    assert client.post("/api/config", json={"voice_model": "huge"}).status_code == 422
    assert client.post("/api/config", json={"voice_language": "de"}).status_code == 422


def test_voice_endpoints_delegate_to_module(client, monkeypatch):
    import app as app_module

    calls = []

    def fake_status(cfg=None):
        return {
            "recording": False,
            "model": cfg.get("voice_model") if cfg else "small",
            "model_ready": True,
            "download": {"active": False, "error": ""},
            "models": [],
        }

    monkeypatch.setattr(app_module.voice, "voice_status", fake_status)
    monkeypatch.setattr(app_module.voice, "start_recording", lambda key: calls.append(("start", key)))
    monkeypatch.setattr(
        app_module.voice,
        "stop_and_transcribe",
        lambda key, lang: calls.append(("stop", key, lang))
        or {"text": "bonjour", "duration_seconds": 1.2, "processing_seconds": 0.3, "silent": False},
    )
    monkeypatch.setattr(app_module.voice, "cancel_recording", lambda: calls.append(("cancel",)) or True)
    monkeypatch.setattr(app_module.voice, "start_model_download", lambda key: calls.append(("download", key)))

    status = client.get("/api/voice/status").json()
    assert status["model"] == "small" and status["model_ready"] is True
    started = client.post("/api/voice/start").json()
    assert started["model"] == "small"
    stopped = client.post("/api/voice/stop").json()
    assert stopped["text"] == "bonjour" and stopped["silent"] is False
    assert stopped["duration_seconds"] == 1.2
    cancelled = client.post("/api/voice/cancel").json()
    assert cancelled["cancelled"] is True
    client.post("/api/voice/model/download", json={})
    client.post("/api/voice/model/download", json={"model": "base"})
    assert calls == [
        ("start", "small"),
        ("stop", "small", "fr"),
        ("cancel",),
        ("download", "small"),
        ("download", "base"),
    ]


def test_voice_endpoint_errors_return_400(client, monkeypatch):
    import app as app_module

    def fail(*args, **kwargs):
        raise app_module.voice.VoiceError("Aucun microphone détecté sur ce PC.")

    monkeypatch.setattr(app_module.voice, "voice_status", lambda cfg=None: {"recording": False})
    monkeypatch.setattr(app_module.voice, "start_recording", fail)
    r = client.post("/api/voice/start")
    assert r.status_code == 400 and r.json()["detail"] == "Aucun microphone détecté sur ce PC."
    monkeypatch.setattr(app_module.voice, "stop_and_transcribe", fail)
    r = client.post("/api/voice/stop")
    assert r.status_code == 400 and "microphone" in r.json()["detail"]
    monkeypatch.setattr(app_module.voice, "start_model_download", fail)
    r = client.post("/api/voice/model/download", json={"model": "base"})
    assert r.status_code == 400
