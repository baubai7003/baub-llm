import json
import sys

import pytest

import secret_store
import storage

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="DPAPI est une API Windows")


def _model(model_id: str, api_key: str) -> dict:
    return {
        "id": model_id,
        "name": "Serveur",
        "provider": "openai_compatible",
        "location": "server",
        "base_url": "https://api.example/v1",
        "model_name": "m",
        "api_key": api_key,
        "description": "",
    }


@windows_only
def test_dpapi_roundtrip_and_hides_plaintext():
    token = secret_store.protect("sk-super-secret-123")
    assert token.startswith(secret_store.DPAPI_PREFIX)
    assert "sk-super-secret-123" not in token
    assert secret_store.unprotect(token) == "sk-super-secret-123"
    # deux chiffrements du même secret donnent des jetons différents (sel aléatoire DPAPI)
    assert secret_store.protect("sk-super-secret-123") != token
    # un secret déjà chiffré n'est pas rechiffré
    assert secret_store.protect(token) == token
    assert secret_store.protect("") == "" and secret_store.unprotect("") == ""


@windows_only
def test_models_json_never_contains_the_plaintext_key(isolated_storage):
    models = [*storage.get_models(), _model("srv", "sk-secret-999")]
    storage.save_models(models)

    raw = storage.MODELS_FILE.read_text(encoding="utf-8")
    assert "sk-secret-999" not in raw
    entry = next(m for m in json.loads(raw) if m["id"] == "srv")
    assert entry["api_key"].startswith(secret_store.DPAPI_PREFIX)

    loaded = next(m for m in storage.get_models() if m["id"] == "srv")
    assert loaded["api_key"] == "sk-secret-999"
    # l'appelant n'a pas été muté
    assert models[-1]["api_key"] == "sk-secret-999"


def test_legacy_plaintext_key_is_readable_and_encrypted_on_next_save(isolated_storage):
    storage.MODELS_FILE.write_text(json.dumps([_model("legacy", "sk-legacy-123")]), encoding="utf-8")
    assert storage.get_models()[0]["api_key"] == "sk-legacy-123"

    storage.save_models(storage.get_models())
    raw = storage.MODELS_FILE.read_text(encoding="utf-8")
    if sys.platform == "win32":
        assert "sk-legacy-123" not in raw
        assert storage.get_models()[0]["api_key"] == "sk-legacy-123"


@windows_only
def test_config_secret_is_encrypted_too(isolated_storage):
    cfg = storage.get_config()
    cfg["brave_api_key"] = "brave-secret-777"
    storage.save_config(cfg)
    assert "brave-secret-777" not in storage.CONFIG_FILE.read_text(encoding="utf-8")
    assert storage.get_config()["brave_api_key"] == "brave-secret-777"


@pytest.mark.parametrize("broken", [secret_store.DPAPI_PREFIX + "AAAA", secret_store.DPAPI_PREFIX + "pas-du-base64!!"])
def test_undecryptable_key_becomes_empty(isolated_storage, broken):
    storage.MODELS_FILE.write_text(json.dumps([_model("bad", broken)]), encoding="utf-8")
    assert storage.get_models()[0]["api_key"] == ""


def test_non_windows_passthrough(monkeypatch):
    monkeypatch.setattr(secret_store.os, "name", "posix")
    assert secret_store.protect("sk-plain") == "sk-plain"
    assert secret_store.unprotect("sk-plain") == "sk-plain"
    assert secret_store.unprotect(secret_store.DPAPI_PREFIX + "AAAA") == ""
