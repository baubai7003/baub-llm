import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import storage  # noqa: E402


@pytest.fixture()
def isolated_storage(tmp_path, monkeypatch):
    """Point the storage module to a temporary folder."""
    data = tmp_path / "data"
    monkeypatch.setattr(storage, "DATA_DIR", data)
    monkeypatch.setattr(storage, "PLUGINS_DIR", tmp_path / "plugins")
    monkeypatch.setattr(storage, "AGENT_WORKSPACE_DIR", tmp_path / "workspace_agent")
    monkeypatch.setattr(storage, "MODELS_LOCAL_DIR", tmp_path / "models_locaux")
    monkeypatch.setattr(storage, "DOCUMENTS_DIR", tmp_path / "documents")
    monkeypatch.setattr(storage, "MODELS_FILE", data / "models.json")
    monkeypatch.setattr(storage, "CONFIG_FILE", data / "config.json")
    monkeypatch.setattr(storage, "TASKS_FILE", data / "tasks.json")
    monkeypatch.setattr(storage, "CONVERSATIONS_FILE", data / "conversations.json")
    monkeypatch.setattr(storage, "USAGE_FILE", data / "usage_stats.json")
    monkeypatch.setattr(storage, "_DIRS_READY", False)
    storage.ensure_dirs()
    return tmp_path
