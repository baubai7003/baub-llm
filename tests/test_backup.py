import json
import zipfile
from io import BytesIO

import pytest

import backup
import storage


def test_export_creates_zip_with_data_and_attachments(isolated_storage):
    storage.save_config({**storage.get_config(), "temperature": 0.3})
    storage.save_conversations([{"id": "c1", "title": "Test", "messages": []}])
    att_dir = isolated_storage / "data" / "attachments"
    att_dir.mkdir(parents=True, exist_ok=True)
    (att_dir / "abcdef123456.txt").write_text("bonjour", encoding="utf-8")
    (att_dir / "ignore.moi").write_text("x", encoding="utf-8")

    info = backup.export_backup()
    path = backup.backup_file_path(info["filename"])
    assert path is not None and path.is_file()
    assert info["filename"].startswith("sauvegarde_baub_")
    with zipfile.ZipFile(path) as zf:
        names = set(zf.namelist())
        assert {"backup_meta.json", "config.json", "models.json", "conversations.json"} <= names
        assert "attachments/abcdef123456.txt" in names
        assert "attachments/ignore.moi" not in names
        assert json.loads(zf.read("config.json"))["temperature"] == 0.3


def test_restore_replaces_data_and_keeps_safety_copy(isolated_storage):
    storage.save_config({**storage.get_config(), "temperature": 0.2})
    storage.save_conversations([{"id": "ancien", "title": "Ancien", "messages": []}])
    info = backup.export_backup()
    raw = backup.backup_file_path(info["filename"]).read_bytes()

    storage.save_config({**storage.get_config(), "temperature": 1.1})
    storage.save_conversations([{"id": "nouveau", "title": "Nouveau", "messages": []}])

    result = backup.restore_backup(raw)
    assert "config.json" in result["restored_files"] and "conversations.json" in result["restored_files"]
    assert storage.get_config()["temperature"] == 0.2
    assert storage.get_conversations()[0]["id"] == "ancien"

    safety = backup.backup_file_path(result["safety_backup"])
    assert safety is not None
    with zipfile.ZipFile(safety) as zf:
        assert json.loads(zf.read("config.json"))["temperature"] == 1.1
        assert json.loads(zf.read("conversations.json"))[0]["id"] == "nouveau"


def test_restore_replaces_attachments(isolated_storage):
    storage.save_conversations([{"id": "c1", "title": "Test", "messages": []}])
    att_dir = isolated_storage / "data" / "attachments"
    att_dir.mkdir(parents=True, exist_ok=True)
    (att_dir / "aaaaaa111111.txt").write_text("texte original", encoding="utf-8")
    raw = backup.backup_file_path(backup.export_backup()["filename"]).read_bytes()

    (att_dir / "bbbbbb222222.txt").write_text("autre fichier", encoding="utf-8")
    backup.restore_backup(raw)
    assert (att_dir / "aaaaaa111111.txt").read_text(encoding="utf-8") == "texte original"
    assert not (att_dir / "bbbbbb222222.txt").exists()


def test_restore_rejects_invalid_archives(isolated_storage):
    with pytest.raises(backup.BackupError, match="vide"):
        backup.restore_backup(b"")
    with pytest.raises(backup.BackupError, match="zip"):
        backup.restore_backup(b"pas un zip")

    empty = BytesIO()
    with zipfile.ZipFile(empty, "w") as zf:
        zf.writestr("autre.txt", "x")
    with pytest.raises(backup.BackupError, match="aucune donnée"):
        backup.restore_backup(empty.getvalue())

    wrong_type = BytesIO()
    with zipfile.ZipFile(wrong_type, "w") as zf:
        zf.writestr("config.json", "[1, 2]")
    with pytest.raises(backup.BackupError, match="config.json"):
        backup.restore_backup(wrong_type.getvalue())

    broken_json = BytesIO()
    with zipfile.ZipFile(broken_json, "w") as zf:
        zf.writestr("models.json", "{pas du json")
    with pytest.raises(backup.BackupError, match="models.json"):
        backup.restore_backup(broken_json.getvalue())


def test_backup_file_path_blocks_traversal(isolated_storage):
    backup.export_backup()
    assert backup.backup_file_path("../config.json") is None
    assert backup.backup_file_path("..\\x.zip") is None
    assert backup.backup_file_path("inconnu.zip") is None


def test_export_prunes_old_backups(isolated_storage):
    folder = backup.backups_dir()
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(backup.KEEP_BACKUPS + 3):
        (folder / f"sauvegarde_baub_20260101_000000_{i:06d}.zip").write_bytes(b"x")
    backup.export_backup()
    remaining = [p.name for p in folder.iterdir() if p.is_file()]
    assert len(remaining) == backup.KEEP_BACKUPS
