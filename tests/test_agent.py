import asyncio

import pytest

import agent
from plugin_manager import LoadedTool


def test_extract_tool_calls_variants():
    text = '<tool_call>```json\n{"name": "calculate", "arguments": {"expression": "1+1"}}\n```</tool_call>'
    assert agent._extract_tool_calls(text) == [("calculate", {"expression": "1+1"})]
    assert agent._extract_tool_calls("<tool_call>{pas json}</tool_call>") == []
    assert agent._extract_tool_calls("juste du texte") == []


def test_trim_history_respects_budget_and_starts_with_user():
    history = [{"role": "assistant", "content": "a" * 10}]
    for i in range(20):
        history.append({"role": "user", "content": f"q{i} " + "x" * 500})
        history.append({"role": "assistant", "content": f"r{i} " + "y" * 500})
    trimmed = agent._trim_history(history, 3000)
    assert sum(len(m["content"]) for m in trimmed) <= 3000
    assert trimmed[0]["role"] == "user"
    assert trimmed[-1]["content"].startswith("r19")


class FakeManager:
    def __init__(self):
        self.calls = []
        self.tool = LoadedTool("t", "echo", "echo", {"type": "object", "properties": {}}, lambda a: "ok")

    def get_enabled_tools(self):
        return [self.tool]

    async def execute_tool_async(self, name, args):
        self.calls.append((name, args))
        return "résultat-bidon"


def _patch(monkeypatch, replies):
    manager = FakeManager()
    queue = list(replies)

    async def fake_chat(cfg, messages, temperature=0.7):
        return queue.pop(0)

    async def fake_stream(cfg, messages, temperature=0.7):
        text = queue.pop(0)
        for i in range(0, len(text), 5):
            yield text[i : i + 5]

    monkeypatch.setattr(agent, "plugin_manager", manager)
    monkeypatch.setattr(agent, "chat_with_model", fake_chat)
    monkeypatch.setattr(agent, "stream_chat_with_model", fake_stream)
    return manager


def test_agent_chat_runs_tool_then_answers(monkeypatch):
    manager = _patch(monkeypatch, ['<tool_call>{"name": "echo", "arguments": {"x": 1}}</tool_call>', "Terminé !"])
    result = asyncio.run(agent.run_agent_chat({}, [], "salut", ""))
    assert result["reply"] == "Terminé !"
    assert result["steps"][0]["tool"] == "echo"
    assert manager.calls == [("echo", {"x": 1})]


def test_stream_hides_tool_call_but_streams_answer(monkeypatch):
    _patch(monkeypatch, ['<tool_call>{"name": "echo", "arguments": {}}</tool_call>', "Voici la réponse finale."])

    async def collect():
        return [e async for e in agent.run_agent_stream({}, [], "salut", "")]

    events = asyncio.run(collect())
    tokens = "".join(e["content"] for e in events if e["type"] == "token")
    assert "<tool_call" not in tokens
    assert tokens == "Voici la réponse finale."
    assert [e["type"] for e in events if e["type"] != "token"] == ["step_start", "step", "done"]
    step_start = next(e for e in events if e["type"] == "step_start")
    assert step_start["tool"] == "echo" and step_start["arguments"] == {}
    step_event = next(e for e in events if e["type"] == "step")
    assert step_event["step"]["status"] == "ok"


def test_step_status_marks_errors(monkeypatch):
    manager = _patch(monkeypatch, ['<tool_call>{"name": "echo", "arguments": {"x": 1}}</tool_call>', "Réponse."])

    async def failing_tool(name, args):
        return "Erreur lors de l'exécution de 'echo' : boom"

    monkeypatch.setattr(manager, "execute_tool_async", failing_tool)
    events = asyncio.run(_stream_and_answer(False))
    step = next(e for e in events if e["type"] == "step")["step"]
    assert step["status"] == "error" and "boom" in step["result"]
    assert [e["type"] for e in events if e["type"] != "token"] == ["step_start", "step", "done"]


def test_repeated_identical_call_is_not_executed_twice(monkeypatch):
    call = '<tool_call>{"name": "echo", "arguments": {"x": 1}}</tool_call>'
    manager = _patch(monkeypatch, [call, call, "fini"])
    result = asyncio.run(agent.run_agent_chat({}, [], "salut", ""))
    assert len(manager.calls) == 1
    assert len(result["steps"]) == 2 and "déjà été exécuté" in result["steps"][1]["result"]


def test_invalid_tool_call_gets_a_second_chance(monkeypatch):
    _patch(monkeypatch, ["<tool_call>{cassé}</tool_call>", "Réponse directe."])
    result = asyncio.run(agent.run_agent_chat({}, [], "salut", ""))
    assert result["reply"] == "Réponse directe."


def test_max_steps_forces_final_answer(monkeypatch):
    call = '<tool_call>{"name": "echo", "arguments": {"x": %d}}</tool_call>'
    _patch(monkeypatch, [call % 1, call % 2, "Conclusion."])
    result = asyncio.run(agent.run_agent_chat({}, [], "salut", "", max_steps=2))
    assert result["reply"] == "Conclusion."
    assert len(result["steps"]) == 2


# ---- Confirmation des outils sensibles ----

DANGEROUS_CALL = '<tool_call>{"name": "danger", "arguments": {"x": 1}}</tool_call>'


def _patch_dangerous(monkeypatch, replies):
    manager = _patch(monkeypatch, replies)
    manager.tool = LoadedTool(
        "t", "danger", "outil sensible", {"type": "object", "properties": {}}, lambda a: "ok", dangerous=True
    )
    agent.broker.always_allowed.clear()
    return manager


async def _stream_and_answer(approved, always=False, cfg=None):
    events = []
    async for e in agent.run_agent_stream(cfg or {}, [], "salut", ""):
        events.append(e)
        if e["type"] == "confirm":
            assert agent.broker.resolve(e["id"], approved, always)
    return events


def test_dangerous_tool_runs_after_approval(monkeypatch):
    manager = _patch_dangerous(monkeypatch, [DANGEROUS_CALL, "Fait."])
    events = asyncio.run(_stream_and_answer(True))
    confirm = next(e for e in events if e["type"] == "confirm")
    assert confirm["tool"] == "danger" and confirm["arguments"] == {"x": 1}
    types = [e["type"] for e in events]
    assert types.index("step_start") < types.index("confirm") < types.index("step")
    assert manager.calls == [("danger", {"x": 1})]
    step = next(e for e in events if e["type"] == "step")["step"]
    assert step["status"] == "ok"
    assert events[-1]["type"] == "done" and events[-1]["reply"] == "Fait."


def test_dangerous_tool_not_run_after_refusal(monkeypatch):
    manager = _patch_dangerous(monkeypatch, [DANGEROUS_CALL, "D'accord, je n'ai rien fait."])
    events = asyncio.run(_stream_and_answer(False))
    assert manager.calls == []
    step = next(e for e in events if e["type"] == "step")["step"]
    assert "refusé" in step["result"] and step["status"] == "refused"


def test_always_allow_skips_next_confirmation(monkeypatch):
    manager = _patch_dangerous(monkeypatch, [DANGEROUS_CALL, "ok", '<tool_call>{"name": "danger", "arguments": {"x": 2}}</tool_call>', "ok2"])
    asyncio.run(_stream_and_answer(True, always=True))
    events = asyncio.run(_stream_and_answer(True))
    assert not any(e["type"] == "confirm" for e in events)
    assert len(manager.calls) == 2
    agent.broker.always_allowed.clear()


def test_confirmation_timeout_cancels_action(monkeypatch):
    manager = _patch_dangerous(monkeypatch, [DANGEROUS_CALL, "Annulé."])
    monkeypatch.setattr(agent, "CONFIRM_TIMEOUT_SECONDS", 0.1)

    async def nobody_answers():
        return [e async for e in agent.run_agent_stream({}, [], "salut", "")]

    events = asyncio.run(nobody_answers())
    assert manager.calls == []
    step = next(e for e in events if e["type"] == "step")["step"]
    assert "Aucune réponse" in step["result"] and step["status"] == "refused"


def test_dangerous_tool_refused_without_ui(monkeypatch):
    manager = _patch_dangerous(monkeypatch, [DANGEROUS_CALL, "fini"])
    result = asyncio.run(agent.run_agent_chat({}, [], "salut", ""))
    assert manager.calls == [] and "confirmer" in result["steps"][0]["result"]


def test_confirmation_can_be_disabled(monkeypatch):
    manager = _patch_dangerous(monkeypatch, [DANGEROUS_CALL, "fini"])
    asyncio.run(agent.run_agent_chat({}, [], "salut", "", confirm_dangerous=False))
    assert manager.calls == [("danger", {"x": 1})]


# ---- Appel d'outils natif + comptage de tokens ----

import providers  # noqa: E402
from usage import record_usage  # noqa: E402

NATIVE_CFG = {"provider": "ollama", "base_url": "http://x", "model_name": "m"}


def _patch_native(monkeypatch, script):
    """script: list of (text, calls) returned by successive model calls."""
    manager = _patch(monkeypatch, [])
    queue = list(script)
    seen_messages = []

    async def fake_native(cfg, messages, tools, temperature=0.7):
        seen_messages.append([dict(m) for m in messages])
        text, calls = queue.pop(0)
        if text:
            yield ("token", text)
        record_usage(100, 10, 0.5)
        yield ("tool_calls", calls)

    monkeypatch.setattr(agent, "stream_chat_with_tools", fake_native)
    agent._NATIVE_UNSUPPORTED.clear()
    return manager, seen_messages


def test_native_tool_calling_flow_and_usage(monkeypatch):
    manager, seen = _patch_native(
        monkeypatch,
        [("", [{"id": "c1", "name": "echo", "arguments": {"x": 1}, "raw_arguments": "{}"}]), ("Voici la réponse.", [])],
    )

    async def run():
        return [e async for e in agent.run_agent_stream(NATIVE_CFG, [], "salut", "")]

    events = asyncio.run(run())
    assert manager.calls == [("echo", {"x": 1})]
    done = events[-1]
    assert done["reply"] == "Voici la réponse." and done["usage"]["tool_mode"] == "native"
    assert done["usage"]["exact"] is True and done["usage"]["prompt_tokens"] == 200 and done["usage"]["tokens_per_second"] == 20.0
    assert "".join(e["content"] for e in events if e["type"] == "token") == "Voici la réponse."
    # 2e appel : le résultat de l'outil est renvoyé au modèle avec le bon identifiant
    roles = [m["role"] for m in seen[1]]
    assert roles[-2:] == ["assistant", "tool"] and seen[1][-1]["tool_call_id"] == "c1"
    # pas de protocole <tool_call> dans le prompt natif
    assert "<tool_call>" not in seen[0][0]["content"]


def test_native_falls_back_to_text_mode_once(monkeypatch):
    manager = _patch(monkeypatch, ['<tool_call>{"name": "echo", "arguments": {}}</tool_call>', "Texte final."])
    calls = {"native": 0}

    async def refuse(cfg, messages, tools, temperature=0.7):
        calls["native"] += 1
        raise providers.NativeToolsUnsupported("does not support tools")
        yield  # pragma: no cover

    monkeypatch.setattr(agent, "stream_chat_with_tools", refuse)
    agent._NATIVE_UNSUPPORTED.clear()
    result = asyncio.run(agent.run_agent_chat(NATIVE_CFG, [], "salut", ""))
    assert result["reply"] == "Texte final." and result["usage"]["tool_mode"] == "text"
    assert manager.calls == [("echo", {})]
    # le modèle est mémorisé : plus d'essai natif ensuite
    _patch(monkeypatch, ["Direct."])
    asyncio.run(agent.run_agent_chat(NATIVE_CFG, [], "bis", ""))
    assert calls["native"] == 1
    agent._NATIVE_UNSUPPORTED.clear()


def test_native_invalid_arguments_are_not_executed(monkeypatch):
    manager, _ = _patch_native(
        monkeypatch,
        [("", [{"id": "c1", "name": "echo", "arguments": None, "raw_arguments": "{pas json"}]), ("Corrigé.", [])],
    )
    result = asyncio.run(agent.run_agent_chat(NATIVE_CFG, [], "salut", ""))
    assert manager.calls == [] and "JSON valide" in result["steps"][0]["result"] and result["reply"] == "Corrigé."
    assert result["steps"][0]["status"] == "error"


def test_native_dangerous_tool_asks_confirmation(monkeypatch):
    manager, _ = _patch_native(
        monkeypatch,
        [("", [{"id": "c1", "name": "danger", "arguments": {"x": 1}, "raw_arguments": "{}"}]), ("Fait.", [])],
    )
    manager.tool = LoadedTool("t", "danger", "sensible", {"type": "object", "properties": {}}, lambda a: "ok", dangerous=True)
    agent.broker.always_allowed.clear()
    events = asyncio.run(_stream_and_answer(True, cfg=NATIVE_CFG))
    assert any(e["type"] == "confirm" for e in events) and manager.calls == [("danger", {"x": 1})]


def test_native_step_limit_gives_final_answer_without_tools(monkeypatch):
    manager = _patch(monkeypatch, ["Conclusion finale."])  # utilisée par la synthèse (sans outils)
    script = [[{"id": f"c{i}", "name": "echo", "arguments": {"n": i}, "raw_arguments": "{}"}] for i in range(2)]

    async def fake_native(cfg, messages, tools, temperature=0.7):
        yield ("tool_calls", script.pop(0))

    monkeypatch.setattr(agent, "stream_chat_with_tools", fake_native)
    agent._NATIVE_UNSUPPORTED.clear()
    result = asyncio.run(agent.run_agent_chat(NATIVE_CFG, [], "salut", "", max_steps=2))
    assert result["reply"] == "Conclusion finale."
    assert [c[1]["n"] for c in manager.calls] == [0, 1] and len(result["steps"]) == 2


def test_usage_is_estimated_when_provider_reports_nothing(monkeypatch):
    _patch(monkeypatch, ["Une réponse assez longue pour compter quelques tokens."])
    result = asyncio.run(agent.run_agent_chat({}, [], "salut", "", use_agent=False))
    u = result["usage"]
    assert u["exact"] is False and u["completion_tokens"] > 5 and u["tool_mode"] == "none"


def test_history_budget_shrinks_for_small_context():
    assert agent._history_budget(24000, None) == 24000
    assert agent._history_budget(24000, 4096) < 7000
    assert agent._history_budget(24000, 32768) == 24000


# ---- Permissions par plugin ----


async def _stream_events(**kwargs):
    return [e async for e in agent.run_agent_stream({}, [], "salut", "", **kwargs)]


def test_plugin_permission_allow_skips_confirmation(monkeypatch):
    manager = _patch_dangerous(monkeypatch, [DANGEROUS_CALL, "Fait."])
    events = asyncio.run(_stream_events(confirm_dangerous=True, plugin_permissions={"t": "allow"}))
    assert not any(e["type"] == "confirm" for e in events)
    assert manager.calls == [("danger", {"x": 1})]
    assert next(e for e in events if e["type"] == "step")["step"]["status"] == "ok"


def test_plugin_permission_block_refuses_without_running(monkeypatch):
    manager = _patch_dangerous(monkeypatch, [DANGEROUS_CALL, "Compris."])
    events = asyncio.run(_stream_events(confirm_dangerous=True, plugin_permissions={"t": "block"}))
    assert manager.calls == []
    step = next(e for e in events if e["type"] == "step")["step"]
    assert step["status"] == "refused" and "bloqué" in step["result"]
    assert not any(e["type"] == "confirm" for e in events)


def test_plugin_permission_ask_confirms_even_if_global_confirmation_off(monkeypatch):
    manager = _patch_dangerous(monkeypatch, [DANGEROUS_CALL, "Fait."])

    async def run():
        events = []
        async for e in agent.run_agent_stream(
            {}, [], "salut", "", confirm_dangerous=False, plugin_permissions={"t": "ask"}
        ):
            events.append(e)
            if e["type"] == "confirm":
                assert agent.broker.resolve(e["id"], True, False)
        return events

    events = asyncio.run(run())
    assert any(e["type"] == "confirm" for e in events)
    assert manager.calls == [("danger", {"x": 1})]


def test_non_dangerous_tool_stays_direct_with_ask_permission(monkeypatch):
    manager = _patch(monkeypatch, ['<tool_call>{"name": "echo", "arguments": {}}</tool_call>', "Ok."])
    events = asyncio.run(_stream_events(confirm_dangerous=True, plugin_permissions={"t": "ask"}))
    assert not any(e["type"] == "confirm" for e in events)
    assert manager.calls == [("echo", {})]


def test_cancelling_stream_while_waiting_confirmation_discards_prompt(monkeypatch):
    manager = _patch_dangerous(monkeypatch, [DANGEROUS_CALL, "Jamais."])

    async def scenario():
        seen = []

        async def consume():
            async for event in agent.run_agent_stream({}, [], "salut", ""):
                seen.append(event)

        task = asyncio.create_task(consume())
        for _ in range(200):
            if any(e["type"] == "confirm" for e in seen):
                break
            await asyncio.sleep(0.01)
        assert any(e["type"] == "confirm" for e in seen)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    assert manager.calls == []
    assert agent.broker._pending == {}
