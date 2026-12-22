import asyncio
import textwrap

import plugin_manager as pm
import storage


def _write_plugin(folder, name, body):
    (folder).mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.py").write_text(textwrap.dedent(body), encoding="utf-8")


SIDE_EFFECT = """
    from pathlib import Path
    Path(__file__).with_suffix(".ran").write_text("x")
    PLUGIN_INFO = {"id": "%s", "name": "Test", "description": "d", "version": "1.0.0"}
    def hello(args):
        return "salut " + str(args.get("n"))
    TOOLS = [{"name": "hello", "description": "dit salut",
              "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]},
              "handler": hello}]
"""


def test_disabled_plugin_is_not_executed(isolated_storage):
    _write_plugin(storage.PLUGINS_DIR, "p1", SIDE_EFFECT % "p1")
    cfg = storage.get_config()
    cfg["enabled_plugins"] = []
    storage.save_config(cfg)
    manager = pm.PluginManager()
    info = manager.reload()
    assert not (storage.PLUGINS_DIR / "p1.ran").exists()
    assert info[0]["enabled"] is False
    assert info[0]["tools"][0]["name"] == "hello"  # still listed thanks to static analysis
    assert manager.get_enabled_tools() == []


def test_enabled_plugin_runs_and_validates(isolated_storage):
    _write_plugin(storage.PLUGINS_DIR, "p2", SIDE_EFFECT % "p2")
    cfg = storage.get_config()
    cfg["enabled_plugins"] = ["p2"]
    storage.save_config(cfg)
    manager = pm.PluginManager()
    manager.reload()
    assert (storage.PLUGINS_DIR / "p2.ran").exists()
    # string "5" is coerced to the integer 5
    assert asyncio.run(manager.execute_tool_async("hello", {"n": "5"})) == "salut 5"
    # missing required argument
    assert "manquant" in asyncio.run(manager.execute_tool_async("hello", {}))
    # unknown tool
    assert "introuvable" in asyncio.run(manager.execute_tool_async("nope", {}))


def test_duplicate_plugin_id_is_reported(isolated_storage):
    _write_plugin(storage.PLUGINS_DIR, "a", SIDE_EFFECT % "same")
    _write_plugin(storage.PLUGINS_DIR, "b", SIDE_EFFECT % "same")
    cfg = storage.get_config()
    cfg["enabled_plugins"] = ["same"]
    storage.save_config(cfg)
    manager = pm.PluginManager()
    plugins = {p["file"]: p for p in manager.reload()}
    assert plugins["b.py"]["error"] and "double" in plugins["b.py"]["error"]


def test_timeout_and_truncation(isolated_storage, monkeypatch):
    _write_plugin(
        storage.PLUGINS_DIR,
        "slow",
        """
        import time
        PLUGIN_INFO = {"id": "slow"}
        def sleepy(args):
            time.sleep(2)
            return "fini"
        def big(args):
            return "x" * 50000
        TOOLS = [
            {"name": "sleepy", "description": "", "parameters": {"type": "object", "properties": {}}, "handler": sleepy},
            {"name": "big", "description": "", "parameters": {"type": "object", "properties": {}}, "handler": big},
        ]
        """,
    )
    cfg = storage.get_config()
    cfg["enabled_plugins"] = ["slow"]
    storage.save_config(cfg)
    manager = pm.PluginManager()
    manager.reload()
    monkeypatch.setattr(pm, "TOOL_TIMEOUT_SECONDS", 0.2)
    assert "délai" in asyncio.run(manager.execute_tool_async("sleepy", {}))
    out = asyncio.run(manager.execute_tool_async("big", {}))
    assert len(out) < pm.MAX_TOOL_RESULT_CHARS + 200 and "tronqué" in out


def test_dangerous_flag_is_read_even_for_disabled_plugin(isolated_storage):
    _write_plugin(
        storage.PLUGINS_DIR,
        "d",
        """
        PLUGIN_INFO = {"id": "d"}
        def w(args): return "x"
        TOOLS = [{"name": "ecrire", "description": "", "dangerous": True,
                  "parameters": {"type": "object", "properties": {}}, "handler": w}]
        """,
    )
    cfg = storage.get_config()
    cfg["enabled_plugins"] = []
    storage.save_config(cfg)
    manager = pm.PluginManager()
    assert manager.reload()[0]["tools"][0]["dangerous"] is True


def test_blocked_plugin_is_hidden_and_refused(isolated_storage):
    _write_plugin(storage.PLUGINS_DIR, "p3", SIDE_EFFECT % "p3")
    cfg = storage.get_config()
    cfg["enabled_plugins"] = ["p3"]
    cfg["plugin_permissions"] = {"p3": "block"}
    storage.save_config(cfg)
    manager = pm.PluginManager()
    info = manager.reload()
    assert info[0]["permission"] == "block"
    assert manager.get_enabled_tools() == []
    out = asyncio.run(manager.execute_tool_async("hello", {"n": 1}))
    assert "bloqué" in out


def test_plugin_permission_defaults_follow_global_confirmation(isolated_storage):
    _write_plugin(storage.PLUGINS_DIR, "p4", SIDE_EFFECT % "p4")
    cfg = storage.get_config()
    cfg["enabled_plugins"] = ["p4"]
    cfg["confirm_dangerous_tools"] = False
    cfg["plugin_permissions"] = {}
    storage.save_config(cfg)
    manager = pm.PluginManager()
    assert manager.reload()[0]["permission"] == "allow"
    assert [t.name for t in manager.get_enabled_tools()] == ["hello"]
    assert pm.effective_plugin_permission("p4") == "allow"

    cfg["confirm_dangerous_tools"] = True
    storage.save_config(cfg)
    assert pm.effective_plugin_permission("p4") == "ask"
    cfg["plugin_permissions"] = {"p4": "allow"}
    storage.save_config(cfg)
    assert pm.effective_plugin_permission("p4") == "allow"
    assert manager.list_plugins()[0]["permission"] == "allow"
