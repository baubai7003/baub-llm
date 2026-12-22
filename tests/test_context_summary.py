"""Tests for automatic context compaction (long conversations summarized and kept)."""

import asyncio
import json
from pathlib import Path

import pytest

import agent
import attachments
import context_summary
import storage
from providers import ProviderError

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

if not (Path(__file__).resolve().parent.parent / "static").is_dir():
    pytest.skip("dossier static/ absent (copie partielle du projet)", allow_module_level=True)


def _messages(count: int, size: int = 200) -> list[dict]:
    messages = []
    for index in range(count):
        if index % 2 == 0:
            messages.append({"role": "user", "content": f"Message {index} " + ("x" * size)})
        else:
            messages.append(
                {
                    "role": "assistant",
                    "content": f"Réponse {index} " + ("y" * size),
                    "steps": [],
                    "model_name": "Modèle test",
                }
            )
    return messages


def _stored_summary(messages: list[dict], covered: int, text: str = "- Ancien résumé") -> dict:
    return {
        "text": text,
        "covered": covered,
        "anchor": context_summary.anchor_for(messages[:covered]),
        "source_chars": context_summary.source_chars(messages[:covered]),
        "created_at": "2026-01-01T10:00:00",
        "updated_at": "2026-01-01T10:00:00",
        "model_name": "Modèle test",
    }


# ---------------- logique de validation / déclenchement ----------------


def test_summary_validation_follows_message_prefix():
    messages = _messages(10, 20)
    summary = _stored_summary(messages, 6, "- Fait important")
    assert context_summary.summary_for_messages(summary, messages)["covered"] == 6
    assert context_summary.summary_for_messages(summary, messages[:4]) is None
    assert context_summary.summary_for_messages(summary, messages[:6]) is not None

    edited_prefix = [dict(m) for m in messages]
    edited_prefix[2]["content"] += " modifié"
    assert context_summary.summary_for_messages(summary, edited_prefix) is None

    edited_tail = [dict(m) for m in messages]
    edited_tail[8]["content"] += " modifié"
    assert context_summary.summary_for_messages(summary, edited_tail) is not None

    public = context_summary.public_view(summary)
    assert public["text"] == "- Fait important" and "anchor" not in public


def test_plan_cutoff_waits_for_enough_messages_and_keeps_recent_tail():
    assert context_summary.plan_cutoff(_messages(8, 200), 0, 2000) is None
    messages = _messages(12, 200)
    cutoff = context_summary.plan_cutoff(messages, 0, 2000)
    assert cutoff == 6 and messages[cutoff]["role"] == "user"

    short = _messages(12, 5)
    assert context_summary.plan_cutoff(short, 0, 2000) is None

    many = _messages(30, 5)
    cutoff = context_summary.plan_cutoff(many, 0, 10**9)
    assert cutoff == 24 and many[cutoff]["role"] == "user" and len(many) - cutoff >= 6


def test_compact_history_summarizes_and_trims(monkeypatch):
    calls = []

    async def fake_chat(model_cfg, messages, temperature=0.7):
        calls.append(messages)
        return "- Résumé des échanges"

    monkeypatch.setattr(context_summary, "chat_with_model", fake_chat)
    history = _messages(12, 200)
    config = {"auto_summary_enabled": True, "max_context_chars": 2000}
    model_cfg = {"id": "m1", "name": "Modèle test", "provider": "openai_compatible"}

    text, remaining, pending = asyncio.run(context_summary.compact_history(config, model_cfg, history, None))
    assert text == "- Résumé des échanges"
    assert len(remaining) == 6 and remaining[0]["content"] == history[6]["content"]
    assert pending["covered"] == 6
    assert pending["anchor"] == context_summary.anchor_for(history[:6])
    assert pending["source_chars"] == context_summary.source_chars(history[:6])
    assert pending["model_name"] == "Modèle test"
    assert pending["created_at"] == pending["updated_at"]

    sent = calls[0]
    assert sent[0]["role"] == "system"
    assert "données à résumer" in sent[0]["content"]
    transcript = sent[1]["content"]
    assert "Message 0" in transcript and "Réponse 5" in transcript
    assert "Message 6" not in transcript


def test_compact_history_incremental_update_reuses_previous_summary(monkeypatch):
    calls = []

    async def fake_chat(model_cfg, messages, temperature=0.7):
        calls.append(messages)
        return "- Résumé mis à jour"

    monkeypatch.setattr(context_summary, "chat_with_model", fake_chat)
    history = _messages(16, 200)
    previous = _stored_summary(history, 6, "- Ancien résumé")
    config = {"auto_summary_enabled": True, "max_context_chars": 2000}
    model_cfg = {"id": "m1", "name": "Modèle test", "provider": "openai_compatible"}

    text, remaining, pending = asyncio.run(context_summary.compact_history(config, model_cfg, history, previous))
    assert text == "- Résumé mis à jour"
    assert pending["covered"] == 10
    assert pending["created_at"] == previous["created_at"]
    assert len(remaining) == 6 and remaining[0]["content"] == history[10]["content"]
    prompt = calls[0][1]["content"]
    assert "- Ancien résumé" in prompt and "Message 6" in prompt and "Réponse 9" in prompt
    assert "Message 10" not in prompt


def test_compact_history_disabled_mock_and_failures_are_safe(monkeypatch):
    calls = []

    async def failing_chat(model_cfg, messages, temperature=0.7):
        calls.append(messages)
        raise ProviderError("Serveur indisponible")

    monkeypatch.setattr(context_summary, "chat_with_model", failing_chat)
    history = _messages(12, 200)
    disabled = {"auto_summary_enabled": False, "max_context_chars": 2000}
    model_cfg = {"id": "m1", "name": "Modèle test", "provider": "openai_compatible"}

    assert asyncio.run(context_summary.compact_history(disabled, model_cfg, history, None)) == ("", history, None)
    assert calls == []

    mock_cfg = {"id": "demo", "name": "Démo", "provider": "mock"}
    assert asyncio.run(
        context_summary.compact_history({"auto_summary_enabled": True, "max_context_chars": 2000}, mock_cfg, history, None)
    ) == ("", history, None)
    assert calls == []

    text, remaining, pending = asyncio.run(
        context_summary.compact_history({"auto_summary_enabled": True, "max_context_chars": 2000}, model_cfg, history, None)
    )
    assert calls and text == "" and remaining == history and pending is None

    longer = _messages(16, 200)
    previous = _stored_summary(longer, 6, "- Ancien résumé")
    text, remaining, pending = asyncio.run(
        context_summary.compact_history(
            {"auto_summary_enabled": True, "max_context_chars": 2000}, model_cfg, longer, previous
        )
    )
    assert text == "- Ancien résumé" and pending is None
    assert remaining == longer[6:]


def test_summarize_segment_chunks_transcript_for_small_local_model(monkeypatch):
    calls = []

    async def fake_chat(model_cfg, messages, temperature=0.7):
        calls.append(messages[-1]["content"])
        return f"- résumé {len(calls)}"

    monkeypatch.setattr(context_summary, "chat_with_model", fake_chat)
    monkeypatch.setattr(context_summary, "get_context_limit", lambda model_cfg: 512)
    history = _messages(12, 700)
    config = {"auto_summary_enabled": True, "max_context_chars": 24000}
    model_cfg = {"id": "g1", "name": "GGUF local", "provider": "local_gguf"}

    text, remaining, pending = asyncio.run(context_summary.compact_history(config, model_cfg, history, None))
    assert text == f"- résumé {len(calls)}"
    assert len(calls) > 1
    assert "- résumé 1" in calls[1] and "Résumé actuel" in calls[1]
    assert pending["covered"] == 6 and len(remaining) == 6


# ---------------- intégration dans l'application ----------------


@pytest.fixture()
def summary_env(isolated_storage, monkeypatch):
    import app as app_module

    static = isolated_storage / "static"
    static.mkdir()
    (static / "index.html").write_text("<html></html>", encoding="utf-8")
    monkeypatch.setattr(app_module, "STATIC_DIR", static)
    chat_calls = []

    async def fake_run(**kwargs):
        chat_calls.append(kwargs)
        return {"reply": "réponse", "steps": [], "usage": None}

    monkeypatch.setattr(app_module, "run_agent_chat", fake_run)
    summary_calls = []

    async def fake_summary(model_cfg, messages, temperature=0.7):
        summary_calls.append({"model_cfg": model_cfg, "messages": messages, "temperature": temperature})
        return "- Décision : utiliser Python\n- L'utilisateur s'appelle Alice"

    monkeypatch.setattr(context_summary, "chat_with_model", fake_summary)
    attachments._PENDING.clear()
    with TestClient(app_module.app, base_url="http://127.0.0.1:8000") as client:
        model = client.post(
            "/api/models",
            json={
                "name": "GGUF test",
                "provider": "local_gguf",
                "location": "local",
                "model_name": "test.gguf",
            },
        ).json()["model"]
        response = client.post(
            "/api/config",
            json={"active_model_id": model["id"], "gguf_context_size": 512},
        )
        assert response.status_code == 200
        yield client, app_module, chat_calls, summary_calls


def _seed_conversation(client, messages: list[dict], summary: dict | None = None) -> str:
    conv_id = client.post("/api/conversations").json()["conversation"]["id"]
    conversations = storage.get_conversations()
    conv = next(c for c in conversations if c["id"] == conv_id)
    conv["messages"] = messages
    if summary is not None:
        conv["context_summary"] = summary
    storage.save_conversations(conversations)
    return conv_id


def test_chat_compacts_long_conversation_and_persists_summary(summary_env):
    client, _app_module, chat_calls, summary_calls = summary_env
    conv_id = _seed_conversation(client, _messages(12, 150))

    response = client.post(
        "/api/chat",
        json={"conversation_id": conv_id, "message": "Question finale", "use_agent": False},
    )
    assert response.status_code == 200
    assert len(summary_calls) == 1
    assert summary_calls[0]["temperature"] == 0.2
    prompt = summary_calls[0]["messages"][-1]["content"]
    assert "Message 0" in prompt and "Réponse 5" in prompt and "Message 6" not in prompt

    sent = chat_calls[0]
    assert sent["history_summary"].startswith("- Décision : utiliser Python")
    assert len(sent["history"]) == 6 and sent["history"][0]["content"].startswith("Message 6")

    body = response.json()["conversation"]
    summary = body["context_summary"]
    assert summary["text"].startswith("- Décision : utiliser Python")
    assert summary["covered"] == 6 and "anchor" not in summary

    stored = next(c for c in storage.get_conversations() if c["id"] == conv_id)
    assert stored["context_summary"]["anchor"] == context_summary.anchor_for(stored["messages"][:6])
    assert len(stored["messages"]) == 14

    state = client.get("/api/state").json()
    public_conv = next(c for c in state["conversations"] if c["id"] == conv_id)
    assert public_conv["context_summary"]["covered"] == 6
    assert "anchor" not in public_conv["context_summary"]


def test_chat_stream_persists_summary_and_sends_it_to_agent(summary_env, monkeypatch):
    client, app_module, _chat_calls, summary_calls = summary_env
    stream_calls = []

    async def fake_stream(**kwargs):
        stream_calls.append(kwargs)
        yield {"type": "token", "content": "Bonjour"}
        yield {"type": "done", "reply": "Bonjour", "steps": [], "usage": None}

    monkeypatch.setattr(app_module, "run_agent_stream", fake_stream)
    conv_id = _seed_conversation(client, _messages(12, 150))

    response = client.post(
        "/api/chat/stream",
        json={"conversation_id": conv_id, "message": "Question finale", "use_agent": False},
    )
    assert response.status_code == 200
    events = [json.loads(line[5:]) for line in response.text.splitlines() if line.startswith("data:")]
    assert events[0]["type"] == "init" and events[-1]["type"] == "done"
    done_conv = events[-1]["conversation"]
    assert done_conv["context_summary"]["text"].startswith("- Décision")
    assert summary_calls and len(summary_calls) == 1
    assert stream_calls[0]["history_summary"] == done_conv["context_summary"]["text"]
    assert len(stream_calls[0]["history"]) == 6


def test_summary_failure_keeps_chat_working_and_disabled_flag_is_respected(summary_env, monkeypatch):
    client, _app_module, chat_calls, summary_calls = summary_env
    conv_id = _seed_conversation(client, _messages(12, 150))

    async def failing_summary(model_cfg, messages, temperature=0.7):
        raise ProviderError("Serveur indisponible")

    monkeypatch.setattr(context_summary, "chat_with_model", failing_summary)
    response = client.post(
        "/api/chat",
        json={"conversation_id": conv_id, "message": "Question finale", "use_agent": False},
    )
    assert response.status_code == 200
    assert "context_summary" not in response.json()["conversation"]
    assert chat_calls[0]["history_summary"] == ""
    assert len(chat_calls[0]["history"]) == 12

    disabled_conv = _seed_conversation(client, _messages(12, 150))
    config = client.post("/api/config", json={"auto_summary_enabled": False})
    assert config.status_code == 200 and config.json()["config"]["auto_summary_enabled"] is False
    calls_before = len(summary_calls)
    response = client.post(
        "/api/chat",
        json={"conversation_id": disabled_conv, "message": "Question finale", "use_agent": False},
    )
    assert response.status_code == 200
    assert "context_summary" not in response.json()["conversation"]
    assert len(summary_calls) == calls_before
    assert chat_calls[1]["history_summary"] == "" and len(chat_calls[1]["history"]) == 12


def test_existing_summary_is_reused_without_calling_summarizer(summary_env):
    client, _app_module, chat_calls, summary_calls = summary_env
    messages = _messages(8, 50)
    conv_id = _seed_conversation(client, messages, _stored_summary(messages, 6))

    response = client.post(
        "/api/chat",
        json={"conversation_id": conv_id, "message": "Suite", "use_agent": False},
    )
    assert response.status_code == 200
    assert summary_calls == []
    assert chat_calls[0]["history_summary"] == "- Ancien résumé"
    assert len(chat_calls[0]["history"]) == 2 and chat_calls[0]["history"][0]["content"].startswith("Message 6")
    assert response.json()["conversation"]["context_summary"]["covered"] == 6


def test_branch_variant_switch_drops_stale_summary(summary_env):
    client, _app_module, _chat_calls, _summary_calls = summary_env
    messages = _messages(8, 50)
    messages[1]["variants"] = [
        {"content": messages[1]["content"], "steps": [], "model_name": "Modèle test"},
        {"content": "Autre réponse", "steps": [], "model_name": "Modèle test"},
    ]
    messages[1]["active_variant"] = 0
    conv_id = _seed_conversation(client, messages, _stored_summary(messages, 6))

    response = client.patch(
        f"/api/conversations/{conv_id}/messages/1/variant",
        json={"variant_index": 1},
    )
    assert response.status_code == 200
    assert "context_summary" not in response.json()["conversation"]
    stored = next(c for c in storage.get_conversations() if c["id"] == conv_id)
    assert "context_summary" not in stored


def test_edit_inside_compacted_prefix_clears_summary(summary_env):
    client, _app_module, chat_calls, summary_calls = summary_env
    messages = _messages(8, 50)
    conv_id = _seed_conversation(client, messages, _stored_summary(messages, 6))

    response = client.post(
        "/api/chat",
        json={
            "conversation_id": conv_id,
            "message": "Message modifié",
            "edit_index": 2,
            "use_agent": False,
        },
    )
    assert response.status_code == 200
    assert summary_calls == []
    assert chat_calls[0]["history_summary"] == "" and len(chat_calls[0]["history"]) == 2
    assert "context_summary" not in response.json()["conversation"]
    stored = next(c for c in storage.get_conversations() if c["id"] == conv_id)
    assert "context_summary" not in stored
    assert stored["messages"][2]["content"] == "Message modifié"


def test_compare_uses_stored_summary_without_regenerating(summary_env, monkeypatch):
    client, app_module, _chat_calls, summary_calls = summary_env
    messages = _messages(8, 50)
    conv_id = _seed_conversation(client, messages, _stored_summary(messages, 6))
    model_b = client.post(
        "/api/models",
        json={"name": "Démo B", "provider": "mock", "location": "local", "model_name": "demo-b"},
    ).json()["model"]
    compare_calls = []

    async def fake_stream(**kwargs):
        compare_calls.append(kwargs)
        yield {"type": "token", "content": "ok"}
        yield {"type": "done", "reply": "ok", "steps": [], "usage": None}

    monkeypatch.setattr(app_module, "run_agent_stream", fake_stream)
    response = client.post(
        "/api/compare/stream",
        json={
            "conversation_id": conv_id,
            "message": "Compare",
            "model_a_id": "demo-local",
            "model_b_id": model_b["id"],
            "use_agent": False,
        },
    )
    assert response.status_code == 200
    assert len(compare_calls) == 2
    for call in compare_calls:
        assert call["history_summary"] == "- Ancien résumé"
        assert len(call["history"]) == 2
    assert summary_calls == []


# ---------------- agent ----------------


def test_build_messages_injects_summary_and_keeps_it_for_synthesis():
    messages, conclude_system = agent._build_messages(
        [{"role": "user", "content": "ancien"}],
        "nouveau",
        "Base",
        [],
        history_summary="- Fait important",
    )
    assert messages[0]["content"] == "Base"
    assert messages[1]["role"] == "system" and "Fait important" in messages[1]["content"]
    assert messages[-1]["content"] == "nouveau"
    assert "Fait important" in conclude_system

    flat = agent._flatten_for_synthesis(messages, conclude_system)
    assert flat[0]["role"] == "system" and "Fait important" in flat[0]["content"]


def test_default_config_enables_auto_summary():
    assert storage.DEFAULT_CONFIG["auto_summary_enabled"] is True


def test_state_exposes_model_context_limit_for_context_gauge(summary_env):
    client, _app_module, _chat_calls, _summary_calls = summary_env
    state = client.get("/api/state").json()
    model = next(m for m in state["models"] if m["provider"] == "local_gguf")
    assert model["context_limit"] == 512

    response = client.post("/api/config", json={"gguf_context_size": 2048})
    assert response.status_code == 200
    state = client.get("/api/state").json()
    model = next(m for m in state["models"] if m["provider"] == "local_gguf")
    assert model["context_limit"] == 2048
