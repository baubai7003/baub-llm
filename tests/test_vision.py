import asyncio
import base64
import io
import json
import zipfile
from pathlib import Path

import httpx
import pytest

import agent
import attachments
import backup
import providers
import storage

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

if not (Path(__file__).resolve().parent.parent / "static").is_dir():
    pytest.skip("dossier static/ absent (copie partielle du projet)", allow_module_level=True)

PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)
JPG_BYTES = b"\xff\xd8\xff\xe0" + b"\x00" * 16 + b"\xff\xd9"
WEBP_BYTES = b"RIFF\x12\x00\x00\x00WEBPVP8 " + b"\x00" * 8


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
def demo_client(isolated_storage, monkeypatch):
    import app as app_module

    static = isolated_storage / "static"
    static.mkdir()
    (static / "index.html").write_text("<html></html>", encoding="utf-8")
    monkeypatch.setattr(app_module, "STATIC_DIR", static)
    attachments._PENDING.clear()
    with TestClient(app_module.app, base_url="http://127.0.0.1:8000") as c:
        yield c


def _upload(client, name, content: bytes):
    return client.post(f"/api/attachments?name={name}", content=content)


# ---------------- upload et validation ----------------


def test_image_upload_accepts_png_jpg_webp_and_rejects_bad_files(isolated_storage):
    attachments._PENDING.clear()
    for name, raw, mime in [
        ("photo.png", PNG_BYTES, "image/png"),
        ("photo.jpg", JPG_BYTES, "image/jpeg"),
        ("photo.jpeg", JPG_BYTES, "image/jpeg"),
        ("photo.webp", WEBP_BYTES, "image/webp"),
    ]:
        info = attachments.save_upload(name, raw)
        assert info["kind"] == "image" and info["mime"] == mime and info["bytes"] == len(raw)
    with pytest.raises(attachments.AttachmentError, match="image"):
        attachments.save_upload("corrompu.png", b"\x89PNG....")
    with pytest.raises(attachments.AttachmentError, match="PNG"):
        attachments.save_upload("anime.gif", b"GIF89a....")
    with pytest.raises(attachments.AttachmentError, match="vide"):
        attachments.save_upload("vide.png", b"")


def test_image_is_stored_outside_conversations_json(isolated_storage):
    attachments._PENDING.clear()
    info = attachments.save_upload("photo.png", PNG_BYTES)
    taken = attachments.take([info["id"]], 10_000)
    assert taken[0]["kind"] == "image" and taken[0]["data"] == base64.b64encode(PNG_BYTES).decode("ascii")
    conv = {
        "id": "conv-img",
        "title": "Photo",
        "created_at": "2026-01-01T00:00:00",
        "messages": [{"role": "user", "content": "Que vois-tu ?", "attachments": taken}],
    }
    storage.save_conversations([conv])

    raw = storage.CONVERSATIONS_FILE.read_text(encoding="utf-8")
    meta = json.loads(raw)[0]["messages"][0]["attachments"][0]
    assert "data" not in meta and meta["kind"] == "image" and meta["mime"] == "image/png" and meta["name"] == "photo.png"
    assert base64.b64encode(PNG_BYTES).decode("ascii") not in raw
    path = storage.DATA_DIR / "attachments" / f"{meta['id']}.png"
    assert path.read_bytes() == PNG_BYTES

    # relecture : pas de base64 dans le message, mais images et texte du modèle disponibles
    reloaded = storage.get_conversations()[0]["messages"][0]
    assert "data" not in reloaded["attachments"][0]
    images = attachments.model_images(reloaded)
    assert images == [{"mime": "image/png", "data": base64.b64encode(PNG_BYTES).decode("ascii")}]
    text = attachments.model_text(reloaded)
    assert "Que vois-tu ?" in text and "[Image jointe : photo.png]" in text and "DONNÉES" in text

    # vue publique : ni données ni texte, mais une URL d'image
    public = attachments.public_view(reloaded)
    att = public["attachments"][0]
    assert att["kind"] == "image" and att["url"] == f"/api/attachments/{meta['id']}/image" and "data" not in att


def test_unreferenced_images_are_pruned_and_referenced_ones_kept(isolated_storage):
    attachments._PENDING.clear()
    keep = attachments.save_upload("garde.png", PNG_BYTES)
    drop = attachments.save_upload("supprime.png", JPG_BYTES)
    kept_taken = attachments.take([keep["id"]], 10_000)
    dropped_taken = attachments.take([drop["id"]], 10_000)
    storage.save_conversations(
        [
            {
                "id": "c1",
                "title": "Test",
                "created_at": "x",
                "messages": [{"role": "user", "content": "a", "attachments": kept_taken}],
            }
        ]
    )
    folder = storage.DATA_DIR / "attachments"
    assert (folder / f"{keep['id']}.png").is_file()
    # une image d'un message supprimé (jamais enregistrée) n'existe pas ; un fichier orphelin est supprimé
    orphan = folder / f"{dropped_taken[0]['id']}.jpg"
    orphan.write_bytes(JPG_BYTES)
    storage.save_conversations(storage.get_conversations())
    assert (folder / f"{keep['id']}.png").is_file() and not orphan.exists()


# ---------------- formats envoyés aux fournisseurs ----------------


def test_supports_vision_by_provider():
    assert providers.supports_vision({"provider": "ollama"})
    assert providers.supports_vision({"provider": "openai_compatible"})
    assert providers.supports_vision({"provider": "mock"})
    assert not providers.supports_vision({"provider": "local_gguf"})


def test_message_conversion_with_images_for_ollama_and_openai():
    messages = [
        {"role": "system", "content": "Tu es utile."},
        {"role": "user", "content": "Que vois-tu ?", "images": [{"mime": "image/png", "data": "QUJD"}]},
        {"role": "assistant", "content": "Une image."},
        {"role": "user", "content": "Et maintenant ?"},
    ]
    ollama = providers._to_ollama_messages(messages)
    assert ollama[0] == {"role": "system", "content": "Tu es utile."}
    assert ollama[1] == {"role": "user", "content": "Que vois-tu ?", "images": ["QUJD"]}
    assert ollama[3] == {"role": "user", "content": "Et maintenant ?"}

    openai_msgs = providers._to_openai_messages(messages)
    assert openai_msgs[0]["content"] == "Tu es utile."
    assert openai_msgs[1]["content"] == [
        {"type": "text", "text": "Que vois-tu ?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}},
    ]
    assert openai_msgs[3]["content"] == "Et maintenant ?"


def _install_fake_http(monkeypatch, handler):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(providers, "_HTTP_CLIENT", client)


def test_ollama_chat_sends_images_field(monkeypatch):
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"message": {"content": "vu"}, "done": True, "prompt_eval_count": 5, "eval_count": 2})

    _install_fake_http(monkeypatch, handler)
    cfg = {"provider": "ollama", "base_url": "http://ollama.test", "model_name": "llava"}
    reply = asyncio.run(
        providers.chat_with_model(
            cfg, [{"role": "user", "content": "Que vois-tu ?", "images": [{"mime": "image/png", "data": "QUJD"}]}]
        )
    )
    assert reply == "vu"
    assert seen["body"]["messages"][-1] == {"role": "user", "content": "Que vois-tu ?", "images": ["QUJD"]}


def test_openai_chat_sends_image_url_parts(monkeypatch):
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "vu"}}], "usage": {"prompt_tokens": 5, "completion_tokens": 2}})

    _install_fake_http(monkeypatch, handler)
    cfg = {"provider": "openai_compatible", "base_url": "http://srv.test/v1", "model_name": "gpt-4o", "api_key": "k"}
    reply = asyncio.run(
        providers.chat_with_model(
            cfg, [{"role": "user", "content": "Que vois-tu ?", "images": [{"mime": "image/png", "data": "QUJD"}]}]
        )
    )
    assert reply == "vu"
    content = seen["body"]["messages"][-1]["content"]
    assert content == [
        {"type": "text", "text": "Que vois-tu ?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}},
    ]


def test_mock_chat_mentions_received_images():
    reply = providers._mock_chat(
        [{"role": "user", "content": "salut", "images": [{"mime": "image/png", "data": "QUJD"}]}]
    )
    assert "1 image(s) reçue(s)" in reply and "Mode Démo" in reply


# ---------------- agent : images du message courant et de l'historique ----------------


def _image_msg(i: int, count: int = 1) -> dict:
    atts = [
        {"id": f"{i:06x}{j:06x}", "name": f"img_{i}_{j}.png", "kind": "image", "mime": "image/png", "data": "QUJD"}
        for j in range(count)
    ]
    return {"role": "user", "content": f"image {i}", "attachments": atts}


def test_build_messages_includes_recent_images_and_caps_total():
    history = []
    for i in range(1, 5):
        history.append(_image_msg(i, 2))
        history.append({"role": "assistant", "content": f"vue {i}"})
    current = [{"mime": "image/png", "data": "Q1"}]
    messages, _ = agent._build_messages(history, "question", "", [], user_images=current)
    assert messages[-1]["role"] == "user" and messages[-1]["images"] == current
    total = sum(len(m.get("images") or []) for m in messages)
    assert total == agent.MAX_IMAGES_IN_CONTEXT == 6
    # la dernière image de l'historique est conservée (2 images pour le message 4)
    msg4 = next(m for m in messages if m["role"] == "user" and "image 4" in m["content"])
    assert len(msg4["images"]) == 2
    # sans support des images (ex. GGUF local), aucune image n'est attachée
    plain, _ = agent._build_messages(history, "question", "", [], user_images=current, include_images=False)
    assert not any(m.get("images") for m in plain)


def test_agent_passes_images_to_vision_provider_only(monkeypatch):
    captured = []

    async def fake_chat(cfg, messages, temperature=0.7):
        captured.append([dict(m) for m in messages])
        return "Vu."

    monkeypatch.setattr(agent, "chat_with_model", fake_chat)
    img = [{"mime": "image/png", "data": "QUJD"}]
    asyncio.run(agent.run_agent_chat({"provider": "ollama"}, [], "Que vois-tu ?", "", use_agent=False, user_images=img))
    assert captured[0][-1]["images"] == img
    asyncio.run(
        agent.run_agent_chat({"provider": "local_gguf"}, [], "Que vois-tu ?", "", use_agent=False, user_images=img)
    )
    assert "images" not in captured[1][-1]


# ---------------- API : envoi, stockage, service de l'image ----------------


def test_chat_with_image_passes_images_and_serves_them(env):
    client, calls = env
    up = _upload(client, "photo.png", PNG_BYTES)
    assert up.status_code == 200 and up.json()["kind"] == "image"
    r = client.post("/api/chat", json={"message": "Que vois-tu ?", "use_agent": False, "attachment_ids": [up.json()["id"]]})
    assert r.status_code == 200
    sent = calls[0]
    assert "Que vois-tu ?" in sent["user_message"] and "[Image jointe : photo.png]" in sent["user_message"]
    assert sent["user_images"] == [{"mime": "image/png", "data": base64.b64encode(PNG_BYTES).decode("ascii")}]

    ui_msg = r.json()["conversation"]["messages"][0]
    att = ui_msg["attachments"][0]
    assert att["kind"] == "image" and att["name"] == "photo.png" and "data" not in att
    img = client.get(att["url"])
    assert img.status_code == 200 and img.content == PNG_BYTES and img.headers["content-type"] == "image/png"
    assert client.get("/api/attachments/zzzzzz/image").status_code == 404

    # message sans texte : consigne par défaut adaptée
    up2 = _upload(client, "capture.webp", WEBP_BYTES)
    r2 = client.post("/api/chat", json={"message": "", "use_agent": False, "attachment_ids": [up2.json()["id"]]})
    assert r2.status_code == 200 and calls[1]["user_message"].startswith("Analyse l'image jointe.")

    # suite de la discussion : l'image reste disponible dans l'historique côté stockage
    conv_id = r.json()["conversation"]["id"]
    client.post("/api/chat", json={"message": "Et ensuite ?", "conversation_id": conv_id, "use_agent": False})
    history = calls[2]["history"]
    assert any(attachments.model_images(m) for m in history)
    trimmed = agent._trim_history(history, 24000)
    assert any(m.get("images") for m in trimmed)


def test_edit_and_regenerate_keep_the_image(env):
    client, calls = env
    up = _upload(client, "photo.png", PNG_BYTES)
    conv_id = client.post(
        "/api/chat", json={"message": "Que vois-tu ?", "use_agent": False, "attachment_ids": [up.json()["id"]]}
    ).json()["conversation"]["id"]

    r = client.post("/api/chat", json={"conversation_id": conv_id, "message": "Décris mieux", "edit_index": 0, "use_agent": False})
    assert r.status_code == 200
    assert calls[1]["user_images"] == [{"mime": "image/png", "data": base64.b64encode(PNG_BYTES).decode("ascii")}]
    assert r.json()["conversation"]["messages"][0]["attachments"][0]["kind"] == "image"

    r2 = client.post("/api/chat", json={"conversation_id": conv_id, "regenerate": True, "use_agent": False})
    assert r2.status_code == 200
    assert calls[2]["user_images"][0]["mime"] == "image/png"


def test_unsupported_provider_rejects_image_without_consuming_it(env):
    client, calls = env
    created = client.post(
        "/api/models",
        json={"name": "GGUF local", "provider": "local_gguf", "location": "local", "model_name": "modele.gguf"},
    )
    assert created.status_code == 200
    gguf_id = created.json()["model"]["id"]
    up = _upload(client, "photo.png", PNG_BYTES)
    refused = client.post(
        "/api/chat",
        json={"message": "Que vois-tu ?", "use_agent": False, "model_id": gguf_id, "attachment_ids": [up.json()["id"]]},
    )
    assert refused.status_code == 400 and "images" in refused.json()["detail"]
    assert calls == []
    # l'image n'a pas été consommée : elle reste utilisable en changeant de modèle
    ok = client.post(
        "/api/chat", json={"message": "Que vois-tu ?", "use_agent": False, "attachment_ids": [up.json()["id"]]}
    )
    assert ok.status_code == 200 and calls[0]["user_images"][0]["mime"] == "image/png"


def test_demo_provider_answers_about_an_image_and_streams(demo_client):
    client = demo_client
    up = _upload(client, "photo.png", PNG_BYTES)
    r = client.post("/api/chat", json={"message": "Que vois-tu ?", "use_agent": False, "attachment_ids": [up.json()["id"]]})
    assert r.status_code == 200 and "1 image(s) reçue(s)" in r.json()["reply"]
    conv = r.json()["conversation"]
    att = conv["messages"][0]["attachments"][0]
    assert client.get(att["url"]).content == PNG_BYTES

    up2 = _upload(client, "photo.jpg", JPG_BYTES)
    with client.stream("POST", "/api/chat/stream", json={"message": "Et là ?", "use_agent": False, "attachment_ids": [up2.json()["id"]]}) as resp:
        body = "".join(resp.iter_text())
    assert '"type": "done"' in body
    events = [json.loads(line[5:]) for line in body.splitlines() if line.startswith("data:")]
    done = events[-1]
    stored = next(c for c in done["conversation"] and [done["conversation"]])
    assert stored["messages"][-2]["attachments"][0]["kind"] == "image"


# ---------------- sauvegarde / restauration ----------------


def test_backup_includes_and_restores_image_attachments(isolated_storage):
    attachments._PENDING.clear()
    info = attachments.save_upload("photo.png", PNG_BYTES)
    taken = attachments.take([info["id"]], 10_000)
    storage.save_conversations(
        [
            {
                "id": "c-img",
                "title": "Image",
                "created_at": "x",
                "messages": [{"role": "user", "content": "Analyse", "attachments": taken}],
            }
        ]
    )
    att_id = taken[0]["id"]
    img_path = storage.DATA_DIR / "attachments" / f"{att_id}.png"
    assert img_path.read_bytes() == PNG_BYTES

    raw = backup.backup_file_path(backup.export_backup()["filename"]).read_bytes()
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        assert f"attachments/{att_id}.png" in zf.namelist()
    img_path.unlink()
    backup.restore_backup(raw)
    assert img_path.read_bytes() == PNG_BYTES
