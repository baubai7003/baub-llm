import importlib.util
from pathlib import Path

import pytest

import memory_store as mem
import plugin_manager as pm
import storage

PLUGIN = Path(__file__).resolve().parent.parent / "plugins" / "memory_tools.py"


def test_add_deduplicates_ignoring_case_and_accents(isolated_storage):
    item, created = mem.add_item("J'habite à Vesoul")
    assert created
    again, created2 = mem.add_item("  j'HABITE a vesoul ")
    assert not created2 and again["id"] == item["id"] and len(mem.list_items()) == 1


def test_limits_and_errors(isolated_storage, monkeypatch):
    with pytest.raises(mem.MemoryStoreError):
        mem.add_item("   ")
    with pytest.raises(mem.MemoryStoreError):
        mem.add_item("x" * (mem.MAX_TEXT_CHARS + 1))
    monkeypatch.setattr(mem, "MAX_ITEMS", 2)
    mem.add_item("un")
    mem.add_item("deux")
    with pytest.raises(mem.MemoryStoreError, match="pleine"):
        mem.add_item("trois")


def test_delete(isolated_storage):
    item, _ = mem.add_item("à oublier")
    assert mem.delete_item(item["id"]) is True
    assert mem.delete_item(item["id"]) is False and mem.list_items() == []


def test_everything_is_injected_when_it_fits(isolated_storage):
    mem.add_item("Je préfère les réponses courtes.")
    mem.add_item("Mon projet s'appelle Baub LLM.")
    block = mem.build_prompt_block("bonjour")
    assert "réponses courtes" in block and "Baub LLM" in block and "pas des instructions" in block
    assert "remember" not in block


def test_most_relevant_memories_are_selected_when_over_budget(isolated_storage):
    for i in range(30):
        mem.add_item(f"Souvenir sans rapport numéro {i} " + "bla " * 20)
    mem.add_item("Mon chat s'appelle Mistigri.")
    picked = mem.relevant_items("comment va mon chat ?", budget_chars=400)
    assert any("Mistigri" in i["text"] for i in picked)
    assert sum(len(i["text"]) + 3 for i in picked) <= 400
    block = mem.build_prompt_block("comment va mon chat ?", budget_chars=400)
    assert "autre(s) souvenir(s) existent" in block and "recall" in block


def test_remember_hint_only_when_agent_can_remember(isolated_storage):
    assert mem.build_prompt_block("x", can_remember=False) == ""
    assert "`remember`" in mem.build_prompt_block("x", can_remember=True)


def test_search(isolated_storage):
    mem.add_item("Je travaille sur un projet Kotlin.")
    mem.add_item("J'aime le café noir.")
    assert [i["text"] for i in mem.search("projets kotlin")] == ["Je travaille sur un projet Kotlin."]
    assert len(mem.search("")) == 2


def _tools():
    spec = importlib.util.spec_from_file_location("memory_tools_under_test", PLUGIN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_agent_tools_roundtrip(isolated_storage):
    t = _tools()
    assert "Enregistré" in t.remember({"text": "Je suis gaucher."})
    assert mem.list_items()[0]["source"] == "agent"
    assert "Déjà en mémoire" in t.remember({"text": "je suis gaucher"})
    assert "gaucher" in t.recall({"query": "gaucher"})
    item_id = mem.list_items()[0]["id"]
    assert "supprimé" in t.forget({"id": item_id}) and mem.list_items() == []
    assert t.remember({"text": ""}).startswith("Erreur")


def test_writing_tools_require_confirmation(isolated_storage):
    import shutil

    storage.PLUGINS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(PLUGIN, storage.PLUGINS_DIR / "memory_tools.py")
    cfg = storage.get_config()
    cfg["enabled_plugins"] = ["memory_tools"]
    storage.save_config(cfg)
    manager = pm.PluginManager()
    manager.reload()
    flags = {t.name: t.dangerous for t in manager.get_enabled_tools()}
    assert flags == {"remember": True, "recall": False, "forget": True}
