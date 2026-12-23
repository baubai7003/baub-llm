import asyncio
import importlib.util
import json
import sys
import threading
import time
import types

import httpx
import pytest

import providers
from usage import UsageTracker, estimate_tokens, usage_var


@pytest.fixture(autouse=True)
def fake_http(monkeypatch):
    """Let each test install a fake HTTP server for the providers."""
    def install(handler):
        providers._HTTP_CLIENT = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    yield install
    providers._HTTP_CLIENT = None


def _collect(gen):
    async def run():
        return [e async for e in gen]

    return asyncio.run(run())


OLLAMA = {"provider": "ollama", "base_url": "http://ollama.test", "model_name": "m"}
OPENAI = {"provider": "openai_compatible", "base_url": "http://srv.test/v1", "model_name": "m", "api_key": "k"}
TOOLS = [{"type": "function", "function": {"name": "echo", "description": "", "parameters": {"type": "object", "properties": {}}}}]


def test_estimate_and_tracker_math():
    assert estimate_tokens("") == 0 and estimate_tokens("a" * 35) == 10
    t = UsageTracker(context_limit=4096)
    t.begin_call()
    t.record(100, 20, 0.5)
    t.end_call([], "", 0.7)
    d = t.to_dict()
    assert d["exact"] is True and d["total_tokens"] == 120 and d["tokens_per_second"] == 40.0
    assert d["context_used"] == 120 and d["context_limit"] == 4096


def test_tracker_estimates_when_server_gives_no_counts():
    t = UsageTracker()
    t.begin_call()
    t.end_call([{"role": "user", "content": "x" * 70}], "y" * 35, 2.0)
    d = t.to_dict()
    assert d["exact"] is False and d["completion_tokens"] == 10 and d["prompt_tokens"] > 20
    assert d["tokens_per_second"] == 5.0


def test_ollama_native_tool_call_and_usage(fake_http):
    lines = [
        {"message": {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "echo", "arguments": {"x": 1}}}]}, "done": False},
        {"message": {"content": ""}, "done": True, "prompt_eval_count": 50, "eval_count": 12, "eval_duration": 1_000_000_000},
    ]
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, content="\n".join(json.dumps(line) for line in lines).encode())

    fake_http(handler)
    tracker = UsageTracker()
    usage_var.set(tracker)
    messages = [
        {"role": "user", "content": "salut"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c0", "name": "echo", "arguments": {"a": 2}}]},
        {"role": "tool", "tool_call_id": "c0", "name": "echo", "content": "ok"},
    ]
    events = _collect(providers.stream_chat_with_tools(OLLAMA, messages, TOOLS, 0.2))
    kind, calls = events[-1]
    assert kind == "tool_calls" and calls[0]["name"] == "echo" and calls[0]["arguments"] == {"x": 1}
    wire = seen["body"]["messages"]
    assert wire[1]["tool_calls"][0]["function"]["arguments"] == {"a": 2} and wire[2]["role"] == "tool"
    assert seen["body"]["tools"] == TOOLS
    d = tracker.to_dict()
    assert (d["prompt_tokens"], d["completion_tokens"], d["tokens_per_second"]) == (50, 12, 12.0)


def test_ollama_model_without_tools_raises_unsupported(fake_http):
    fake_http(lambda r: httpx.Response(400, json={"error": "registry.ollama.ai/library/gemma does not support tools"}))
    with pytest.raises(providers.NativeToolsUnsupported):
        _collect(providers.stream_chat_with_tools(OLLAMA, [{"role": "user", "content": "x"}], TOOLS))


def _sse(*chunks):
    return ("".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n").encode()


def test_openai_streamed_tool_call_arguments_are_assembled(fake_http):
    chunks = [
        {"choices": [{"delta": {"role": "assistant", "content": "Je cherche. "}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "echo", "arguments": '{"x"'}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": ": 1}"}}]}}]},
        {"choices": [], "usage": {"prompt_tokens": 80, "completion_tokens": 9}},
    ]
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, content=_sse(*chunks))

    fake_http(handler)
    tracker = UsageTracker()
    usage_var.set(tracker)
    messages = [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c0", "name": "echo", "arguments": {"a": 2}}]},
        {"role": "tool", "tool_call_id": "c0", "name": "echo", "content": "ok"},
    ]
    events = _collect(providers.stream_chat_with_tools(OPENAI, messages, TOOLS))
    assert ("token", "Je cherche. ") in events
    calls = events[-1][1]
    assert calls == [{"id": "call_1", "name": "echo", "arguments": {"x": 1}, "raw_arguments": '{"x": 1}'}]
    assert seen["body"]["messages"][0]["tool_calls"][0]["function"]["arguments"] == '{"a": 2}'
    assert seen["body"]["messages"][1] == {"role": "tool", "tool_call_id": "c0", "content": "ok"}
    assert seen["body"]["stream_options"] == {"include_usage": True}
    assert tracker.to_dict()["prompt_tokens"] == 80


def test_openai_retries_without_stream_options(fake_http):
    bodies = []

    def handler(request):
        body = json.loads(request.content)
        bodies.append(body)
        if "stream_options" in body:
            return httpx.Response(400, text="Unknown parameter: stream_options")
        return httpx.Response(200, content=_sse({"choices": [{"delta": {"content": "Bonjour"}}]}))

    fake_http(handler)
    events = _collect(providers.stream_chat_with_model(OPENAI, [{"role": "user", "content": "x"}]))
    assert events == ["Bonjour"] and len(bodies) == 2 and "stream_options" not in bodies[1]


def test_openai_invalid_json_arguments_are_flagged(fake_http):
    chunks = [{"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c", "function": {"name": "echo", "arguments": "{pas json"}}]}}]}]
    fake_http(lambda r: httpx.Response(200, content=_sse(*chunks)))
    calls = _collect(providers.stream_chat_with_tools(OPENAI, [{"role": "user", "content": "x"}], TOOLS))[-1][1]
    assert calls[0]["arguments"] is None


def test_gguf_context_size_comes_from_config(isolated_storage):
    cfg = {"provider": "local_gguf"}
    assert providers.get_context_limit(cfg) == 4096
    import storage

    c = storage.get_config()
    c["gguf_context_size"] = 8192
    storage.save_config(c)
    assert providers.get_context_limit(cfg) == 8192
    assert providers.get_context_limit({"provider": "ollama"}) is None


def test_parse_ollama_context_prefers_num_ctx_parameter():
    assert providers._parse_ollama_context({"parameters": "temperature 0.7\nnum_ctx 8192\nstop x"}) == 8192
    assert providers._parse_ollama_context({"parameters": "num_ctx 0"}) is None


def test_parse_ollama_context_reads_model_info():
    show = {
        "parameters": "stop <|eot|>",
        "model_info": {"general.architecture": "qwen2", "qwen2.context_length": 32768, "qwen2.embedding_length": 4096},
    }
    assert providers._parse_ollama_context(show) == 32768
    assert providers._parse_ollama_context({"model_info": {"foo.context_length": 16384}}) == 16384
    assert providers._parse_ollama_context({"model_info": {"general.architecture": "x", "x.embedding_length": 4096}}) is None
    assert providers._parse_ollama_context({}) is None


def test_ollama_context_is_detected_once_and_cached(fake_http, monkeypatch):
    monkeypatch.setattr(providers, "_ollama_context_cache", {})
    calls = []

    def handler(request):
        calls.append(str(request.url))
        assert json.loads(request.content)["model"] == "m"
        return httpx.Response(200, json={"model_info": {"general.architecture": "llama", "llama.context_length": 131072}})

    fake_http(handler)
    cfg = dict(OLLAMA)
    assert providers.get_context_limit(cfg) is None  # pas encore détecté
    assert asyncio.run(providers.refresh_context_limit(cfg)) == 131072
    assert providers.get_context_limit(cfg) == 131072
    assert asyncio.run(providers.refresh_context_limit(cfg)) == 131072
    assert calls == ["http://ollama.test/api/show"]


def test_ollama_context_failure_is_cached_briefly(fake_http, monkeypatch):
    monkeypatch.setattr(providers, "_ollama_context_cache", {})
    calls = []

    def handler(request):
        calls.append(1)
        raise httpx.ConnectError("refusé")

    fake_http(handler)
    cfg = dict(OLLAMA)
    assert asyncio.run(providers.refresh_context_limit(cfg)) is None
    assert providers.get_context_limit(cfg) is None
    asyncio.run(providers.refresh_context_limit(cfg))  # échec récent : pas de nouvelle requête
    assert len(calls) == 1
    # après expiration du délai d'échec, une nouvelle tentative est faite
    providers._ollama_context_cache[providers._ollama_context_key(cfg)] = (time.monotonic() - 1000, None)
    asyncio.run(providers.refresh_context_limit(cfg))
    assert len(calls) == 2 


class _FakeLlama:
    instances = 0
    last_n_gpu_layers = None

    def __init__(self, model_path, n_ctx, verbose=False, n_gpu_layers=0):
        self.model_path = model_path
        self.n_ctx = n_ctx
        self.n_gpu_layers = n_gpu_layers
        type(self).instances += 1
        type(self).last_n_gpu_layers = n_gpu_layers

    def create_chat_completion(self, messages, temperature=0.7, stream=False, **kwargs):
        if not stream:
            return {
                "choices": [{"message": {"content": "Bonjour !"}}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 2},
            }

        def chunks():
            for piece in ("Bon", "jour", " !"):
                yield {"choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]}
            yield {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}

        return chunks()


class _ContextOverflowLlama(_FakeLlama):
    def create_chat_completion(self, messages, temperature=0.7, stream=False, **kwargs):
        raise ValueError("Requested tokens (9000) exceed context window of 4096")


class _SilentLlama(_FakeLlama):
    def create_chat_completion(self, messages, temperature=0.7, stream=False, **kwargs):
        return iter([{"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}])


class _BrokenLlama(_FakeLlama):
    def __init__(self, model_path, n_ctx, verbose=False, **kwargs):
        raise ValueError(f"Failed to load model from file: {model_path}")


class _EndlessLlama(_FakeLlama):
    produced = 0

    def create_chat_completion(self, messages, temperature=0.7, stream=False, **kwargs):
        def chunks():
            while True:
                type(self).produced += 1
                yield {"choices": [{"index": 0, "delta": {"content": "x"}, "finish_reason": None}]}

        return chunks()


def _fake_gguf(tmp_path, monkeypatch, llama_cls=None, content=None):
    gguf = tmp_path / "modele.gguf"
    gguf.write_bytes(content if content is not None else b"GGUF")
    module = types.ModuleType("llama_cpp")
    module.Llama = llama_cls or _FakeLlama
    monkeypatch.setitem(sys.modules, "llama_cpp", module)
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        providers.importlib.util,
        "find_spec",
        lambda name, *a, **k: object() if name == "llama_cpp" else real_find_spec(name, *a, **k),
    )
    monkeypatch.setattr(providers, "_GGUF_CACHE", {})
    return {"provider": "local_gguf", "model_name": str(gguf)}


def test_gguf_stream_delivers_tokens_before_completion(isolated_storage, tmp_path, monkeypatch):
    cfg = _fake_gguf(tmp_path, monkeypatch)

    async def run():
        gen = providers.stream_chat_with_model(cfg, [{"role": "user", "content": "salut"}], 0.3)
        first = await gen.__anext__()
        rest = [t async for t in gen]
        return first, rest

    first, rest = asyncio.run(run())
    assert first == "Bon" and rest == ["jour", " !"]


def test_gguf_non_stream_usage_stays_exact(isolated_storage, tmp_path, monkeypatch):
    cfg = _fake_gguf(tmp_path, monkeypatch)
    tracker = UsageTracker()
    usage_var.set(tracker)
    tracker.begin_call()
    reply = asyncio.run(providers.chat_with_model(cfg, [{"role": "user", "content": "salut"}]))
    tracker.end_call([{"role": "user", "content": "x" * 70}], reply, 1.0)
    assert reply == "Bonjour !"
    d = tracker.to_dict()
    assert d["exact"] is True and (d["prompt_tokens"], d["completion_tokens"]) == (7, 2)


def test_gguf_model_is_loaded_once_and_shared(isolated_storage, tmp_path, monkeypatch):
    _FakeLlama.instances = 0
    cfg = _fake_gguf(tmp_path, monkeypatch)
    _collect(providers.stream_chat_with_model(cfg, [{"role": "user", "content": "a"}], 0.3))
    _collect(providers.stream_chat_with_model(cfg, [{"role": "user", "content": "b"}], 0.3))
    assert _FakeLlama.instances == 1


def test_gguf_gpu_layers_follow_config_and_engine_support(isolated_storage, tmp_path, monkeypatch):
    import storage

    cfg = _fake_gguf(tmp_path, monkeypatch)
    monkeypatch.setattr(providers.model_compat, "llama_gpu_support", lambda: False)
    assert providers._gguf_gpu_layers() == 0
    assert asyncio.run(providers.chat_with_model(cfg, [{"role": "user", "content": "salut"}])) == "Bonjour !"
    assert _FakeLlama.last_n_gpu_layers == 0

    monkeypatch.setattr(providers.model_compat, "llama_gpu_support", lambda: True)
    assert providers._gguf_gpu_layers() == -1
    c = storage.get_config()
    c["gguf_gpu_layers"] = 12
    storage.save_config(c)
    assert providers._gguf_gpu_layers() == 12
    _FakeLlama.instances = 0
    _collect(providers.stream_chat_with_model(cfg, [{"role": "user", "content": "b"}], 0.3))
    assert _FakeLlama.last_n_gpu_layers == 12 and _FakeLlama.instances == 1
    c["gguf_gpu_layers"] = 0
    storage.save_config(c)
    assert providers._gguf_gpu_layers() == 0
    c["gguf_gpu_layers"] = 9999
    storage.save_config(c)
    assert providers._gguf_gpu_layers() == 512


def test_gguf_stream_maps_context_window_error(isolated_storage, tmp_path, monkeypatch):
    cfg = _fake_gguf(tmp_path, monkeypatch, _ContextOverflowLlama)
    with pytest.raises(providers.ProviderError, match="contexte"):
        _collect(providers.stream_chat_with_model(cfg, [{"role": "user", "content": "x"}], 0.3))


def test_gguf_empty_stream_is_reported_as_error(isolated_storage, tmp_path, monkeypatch):
    cfg = _fake_gguf(tmp_path, monkeypatch, _SilentLlama)
    with pytest.raises(providers.ProviderError, match="vide"):
        _collect(providers.stream_chat_with_model(cfg, [{"role": "user", "content": "x"}], 0.3))


def test_gguf_load_failure_hints_at_outdated_runtime(isolated_storage, tmp_path, monkeypatch):
    cfg = _fake_gguf(tmp_path, monkeypatch, _BrokenLlama)
    with pytest.raises(providers.ProviderError, match="llama-cpp-python") as err:
        asyncio.run(providers.chat_with_model(cfg, [{"role": "user", "content": "x"}]))
    text = str(err.value)
    assert "Failed to load model" in text
    assert "Diagnostic du fichier GGUF :" in text
    assert "illisible ou invalide" in text


def test_gguf_load_failure_reports_incomplete_mtp_file(isolated_storage, tmp_path, monkeypatch):
    from test_model_compat import make_gguf

    data = make_gguf(
        arch="qwen4exp",
        tensor_types=(30, 0),
        names=("blk.40.nextn.hc_head_up.weight", "output.weight"),
        block_count=41,
    )
    cfg = _fake_gguf(tmp_path, monkeypatch, _BrokenLlama, content=data)
    with pytest.raises(providers.ProviderError) as err:
        _collect(providers.stream_chat_with_model(cfg, [{"role": "user", "content": "x"}], 0.3))
    text = str(err.value)
    assert "Failed to load model" in text
    assert "Diagnostic du fichier GGUF :" in text
    assert "GGUF : architecture qwen4exp" in text
    assert "❌" in text and "Fichier incomplet" in text and "MTP" in text


def test_gguf_stream_stops_the_worker_when_closed_early(isolated_storage, tmp_path, monkeypatch):
    _EndlessLlama.produced = 0
    cfg = _fake_gguf(tmp_path, monkeypatch, _EndlessLlama)

    async def run():
        gen = providers.stream_chat_with_model(cfg, [{"role": "user", "content": "x"}], 0.3)
        assert await gen.__anext__() == "x"
        await gen.aclose()

    asyncio.run(run())
    for _ in range(100):
        if not any(t.name == "baub-gguf-stream" and t.is_alive() for t in threading.enumerate()):
            break
        time.sleep(0.02)
    else:
        pytest.fail("le thread de génération GGUF ne s'est pas arrêté")
    produced = _EndlessLlama.produced
    time.sleep(0.05)
    assert _EndlessLlama.produced == produced


def _patch_providers_httpx(monkeypatch, handler):
    real_client = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(providers.httpx, "AsyncClient", factory)


def test_list_ollama_models_returns_models_and_metadata(monkeypatch):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        return httpx.Response(
            200,
            json={
                "models": [
                    {
                        "name": "llama3.2:latest",
                        "size": 2019393189,
                        "modified_at": "2026-01-01T10:00:00Z",
                        "details": {"parameter_size": "3.2B", "quantization_level": "Q4_K_M", "family": "llama"},
                    },
                    {"name": "mistral:7b"},
                    {"size": 123},
                    "pas un objet",
                ]
            },
        )

    _patch_providers_httpx(monkeypatch, handler)
    models = asyncio.run(providers.list_ollama_models("http://localhost:11434/"))
    assert seen["url"] == "http://localhost:11434/api/tags"
    assert [m["name"] for m in models] == ["llama3.2:latest", "mistral:7b"]
    assert models[0]["size_bytes"] == 2019393189
    assert models[0]["parameter_size"] == "3.2B" and models[0]["quantization"] == "Q4_K_M"
    assert models[1]["size_bytes"] is None and models[1]["parameter_size"] == ""


def test_list_ollama_models_uses_default_url_and_reports_errors(monkeypatch):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if "localhost:11434" not in str(request.url):
            return httpx.Response(500)
        return httpx.Response(200, json={"models": []})

    _patch_providers_httpx(monkeypatch, handler)
    assert asyncio.run(providers.list_ollama_models("")) == []
    assert calls == ["http://localhost:11434/api/tags"]

    with pytest.raises(ValueError, match="invalide"):
        asyncio.run(providers.list_ollama_models("ftp://localhost"))
    with pytest.raises(ValueError, match="invalide"):
        asyncio.run(providers.list_ollama_models("http://user:pass@localhost:11434"))
    with pytest.raises(providers.ProviderError, match="HTTP 500"):
        asyncio.run(providers.list_ollama_models("http://serveur.test:11434"))


def test_list_ollama_models_unreachable_server(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    _patch_providers_httpx(monkeypatch, handler)
    with pytest.raises(providers.ProviderError, match="Impossible de joindre Ollama"):
        asyncio.run(providers.list_ollama_models("http://localhost:11434"))
    result = asyncio.run(providers.test_connection({"provider": "ollama", "base_url": "http://localhost:11434"}))
    assert result["ok"] is False and "Impossible de joindre Ollama" in result["message"]


def test_list_openai_models_builds_url_auth_and_metadata(monkeypatch):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(
            200,
            json={
                "data": [
                    {"id": "local-model", "owned_by": "lmstudio"},
                    {"id": "qwen2.5-7b-instruct", "owner": "vllm"},
                    {"owned_by": "sans-id"},
                    "pas un objet",
                ]
            },
        )

    _patch_providers_httpx(monkeypatch, handler)
    models = asyncio.run(providers.list_openai_models("http://localhost:1234", "sk-test"))
    assert seen["url"] == "http://localhost:1234/v1/models"
    assert seen["auth"] == "Bearer sk-test"
    assert [m["name"] for m in models] == ["local-model", "qwen2.5-7b-instruct"]
    assert models[0]["owner"] == "lmstudio" and models[1]["owner"] == "vllm"
    assert models[0]["size_bytes"] is None and models[0]["parameter_size"] == ""

    models = asyncio.run(providers.list_openai_models("http://localhost:8000/v1/", "  "))
    assert seen["url"] == "http://localhost:8000/v1/models"
    assert seen["auth"] is None
    assert [m["name"] for m in models] == ["local-model", "qwen2.5-7b-instruct"]


def test_list_openai_models_limits_and_reports_errors(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models") and request.url.host == "gros.test":
            return httpx.Response(200, json={"data": [{"id": f"m{i}"} for i in range(205)]})
        if request.url.host == "refus.test":
            return httpx.Response(401, json={"error": {"message": "invalid api key"}})
        raise httpx.ConnectError("refused", request=request)

    _patch_providers_httpx(monkeypatch, handler)
    models = asyncio.run(providers.list_openai_models("http://gros.test:8000"))
    assert len(models) == 200 and models[0]["name"] == "m0"

    with pytest.raises(providers.ProviderError, match="HTTP 401"):
        asyncio.run(providers.list_openai_models("http://refus.test:8000"))
    with pytest.raises(providers.ProviderError, match="Impossible de joindre le serveur"):
        asyncio.run(providers.list_openai_models("http://injoignable.test:8000"))
    with pytest.raises(ValueError, match="vide"):
        asyncio.run(providers.list_openai_models(""))
    with pytest.raises(ValueError, match="invalide"):
        asyncio.run(providers.list_openai_models("ftp://serveur"))
