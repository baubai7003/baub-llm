import storage


def test_json_roundtrip(isolated_storage):
    path = storage.DATA_DIR / "x.json"
    storage.write_json(path, {"a": 1})
    assert storage.read_json(path) == {"a": 1}


def test_corrupted_json_is_backed_up(isolated_storage):
    storage.CONFIG_FILE.write_text("{pas du json", encoding="utf-8")
    cfg = storage.get_config()
    assert cfg["active_model_id"] == "demo-local"
    assert list(storage.DATA_DIR.glob("config.json.corrupted.*.bak"))


def test_config_defaults_and_conversation(isolated_storage):
    assert storage.get_config()["max_context_chars"] == 24000
    conv = storage.create_conversation("Test")
    assert len(conv["id"]) == 12
    assert storage.get_conversations()[0]["id"] == conv["id"]
