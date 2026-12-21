import importlib.util
import shutil
from pathlib import Path

import httpx
import pytest

PLUGIN = Path(__file__).resolve().parent.parent / "plugins" / "web_search.py"

DDG_PAGE = """
<html><body><div class="results">
 <div class="result result--ad">
  <a class="result__a" href="https://duckduckgo.com/y.js?ad_provider=x">Publicité</a>
  <a class="result__snippet" href="https://duckduckgo.com/y.js">Annonce</a>
 </div>
 <div class="result results_links web-result"><div class="links_main result__body">
  <h2 class="result__title"><a rel="nofollow" class="result__a"
     href="//duckduckgo.com/l/?uddg=https%3A%2F%2Ffr.wikipedia.org%2Fwiki%2FPython_%28langage%29&amp;rut=abc">Python — <b>Wikipédia</b></a></h2>
  <a class="result__snippet" href="//duckduckgo.com/l/?uddg=x">Python est un <b>langage</b> de programmation &amp; plus.</a>
 </div></div>
 <div class="result"><h2><a class="result__a" href="https://www.python.org/">Welcome to Python.org</a></h2></div>
 <div class="result"><h2><a class="result__a" href="javascript:alert(1)">Lien piégé</a></h2></div>
</div></body></html>
"""

BRAVE_JSON = {
    "web": {
        "results": [
            {"title": "Titre <strong>Brave</strong>", "url": "https://exemple.fr/a", "description": "Une <strong>description</strong>."},
            {"title": "Sans lien valide", "url": "ftp://exemple.fr", "description": "x"},
        ]
    }
}


@pytest.fixture()
def ws(isolated_storage, monkeypatch):
    spec = importlib.util.spec_from_file_location("web_search_under_test", PLUGIN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.delenv("BRAVE_API_KEY", raising=False)
    return module


def _serve(ws, monkeypatch, handler):
    monkeypatch.setattr(ws, "_client", lambda: httpx.Client(transport=httpx.MockTransport(handler)))


def test_duckduckgo_results_are_parsed_and_cleaned(ws, monkeypatch):
    seen = {}

    def handler(request):
        seen["body"] = request.content.decode()
        return httpx.Response(200, text=DDG_PAGE)

    _serve(ws, monkeypatch, handler)
    out = ws.web_search({"query": "python langage"})
    assert "https://fr.wikipedia.org/wiki/Python_(langage)" in out
    assert "Python — Wikipédia" in out and "langage de programmation & plus." in out
    assert "https://www.python.org/" in out
    assert "Publicité" not in out and "javascript" not in out and "Lien piégé" not in out
    assert "DONNÉES" in out and "fetch_url" in out
    assert "kl=fr-fr" in seen["body"] and "q=python+langage" in seen["body"]


def test_duckduckgo_antibot_page_gives_clear_error(ws, monkeypatch):
    _serve(ws, monkeypatch, lambda r: httpx.Response(200, text="<html><div class='anomaly-modal'>captcha</div></html>"))
    out = ws.web_search({"query": "x"})
    assert out.startswith("Erreur de recherche web") and "anti-robot" in out


def test_no_results_message(ws, monkeypatch):
    _serve(ws, monkeypatch, lambda r: httpx.Response(200, text="<html><body>rien</body></html>"))
    assert "Aucun résultat" in ws.web_search({"query": "zzzz"})


def test_brave_is_used_when_a_key_is_set_and_count_is_clamped(ws, monkeypatch):
    monkeypatch.setenv("BRAVE_API_KEY", "secret")
    seen = {}

    def handler(request):
        seen["token"] = request.headers.get("x-subscription-token")
        seen["params"] = dict(request.url.params)
        return httpx.Response(200, json=BRAVE_JSON)

    _serve(ws, monkeypatch, handler)
    out = ws.web_search({"query": "météo", "max_results": 99, "region": "us-en"})
    assert seen["token"] == "secret" and seen["params"]["count"] == "10" and seen["params"]["search_lang"] == "en"
    assert "Brave Search" in out and "Titre Brave" in out and "Une description." in out
    assert "ftp://" not in out


def test_brave_failure_falls_back_to_duckduckgo(ws, monkeypatch):
    monkeypatch.setenv("BRAVE_API_KEY", "mauvaise")

    def handler(request):
        if "brave" in str(request.url):
            return httpx.Response(401, json={})
        return httpx.Response(200, text=DDG_PAGE)

    _serve(ws, monkeypatch, handler)
    out = ws.web_search({"query": "python"})
    assert "Clé API Brave refusée" in out and "via DuckDuckGo" in out and "python.org" in out


def test_empty_query_and_bad_region(ws, monkeypatch):
    assert ws.web_search({"query": " "}).startswith("Erreur")
    seen = {}

    def handler(request):
        seen["body"] = request.content.decode()
        return httpx.Response(200, text=DDG_PAGE)

    _serve(ws, monkeypatch, handler)
    ws.web_search({"query": "a", "region": "n'importe quoi"})
    assert "kl=fr-fr" in seen["body"]


def test_search_tool_requires_confirmation(isolated_storage):
    import plugin_manager as pm
    import storage

    storage.PLUGINS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(PLUGIN, storage.PLUGINS_DIR / "web_search.py")
    cfg = storage.get_config()
    cfg["enabled_plugins"] = ["web_search"]
    storage.save_config(cfg)
    manager = pm.PluginManager()
    manager.reload()
    tool = manager.get_enabled_tools()[0]
    assert tool.name == "web_search" and tool.dangerous is True
