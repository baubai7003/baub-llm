import asyncio
import struct

import httpx
import pytest

import model_compat

GIB = 1024**3


def _s(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _kv(key: str, vtype: int, payload: bytes) -> bytes:
    return _s(key) + struct.pack("<I", vtype) + payload


def _tensor_info(name: str, dims: tuple[int, ...], ttype: int) -> bytes:
    data = _s(name) + struct.pack("<I", len(dims))
    data += struct.pack("<" + "Q" * len(dims), *dims)
    return data + struct.pack("<I", ttype) + struct.pack("<Q", 0)


def make_gguf(
    arch: str = "llama",
    tensor_types: tuple[int, ...] = (0, 12),
    context: int = 1048576,
    *,
    names: tuple[str, ...] | None = None,
    block_count: int | None = None,
    extra_kvs: tuple[bytes, ...] = (),
) -> bytes:
    """Minimal GGUF v3 file with metadata arrays to exercise skipping."""
    if names is None:
        names = tuple(f"blk.{i}.weight" for i in range(len(tensor_types)))
    if len(names) != len(tensor_types):
        raise ValueError("names et tensor_types doivent avoir la même longueur")
    if block_count is None:
        block_count = len(names)
    kvs = [
        _kv("general.architecture", 8, _s(arch)),
        _kv("general.file_type", 4, struct.pack("<I", 7)),
        _kv(f"{arch}.context_length", 4, struct.pack("<I", context)),
        _kv(f"{arch}.block_count", 4, struct.pack("<I", block_count)),
        _kv("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 3) + b"".join(_s(t) for t in ("<unk>", "<s>", "bonjour"))),
        _kv("tokenizer.ggml.scores", 9, struct.pack("<IQ", 6, 2) + struct.pack("<ff", 0.0, -1.0)),
        *extra_kvs,
    ]
    tensors = b"".join(_tensor_info(name, (4, 4), t) for name, t in zip(names, tensor_types, strict=True))
    return b"GGUF" + struct.pack("<IQQ", 3, len(tensor_types), len(kvs)) + b"".join(kvs) + tensors


def _system(**overrides):
    base = {
        "ram_total_bytes": 16 * GIB,
        "ram_available_bytes": 8 * GIB,
        "disk_free_bytes": 100 * GIB,
        "cpu": "Test CPU",
        "cpu_count": 8,
        "llama_cpp_version": "0.3.38",
        "gguf_ready": True,
    }
    base.update(overrides)
    return base


def _texts(result) -> str:
    return " | ".join(c["text"] for c in result["checks"])


def _levels(result) -> set[str]:
    return {c["level"] for c in result["checks"]}


def test_inspect_local_gguf_reads_metadata_and_skips_arrays(tmp_path):
    data = make_gguf(arch="inkling2_loop", tensor_types=(0, 8, 19, 42), block_count=24)
    path = tmp_path / "modele.gguf"
    path.write_bytes(data)
    info = asyncio.run(model_compat.inspect_gguf_file(path))
    assert info["architecture"] == "inkling2_loop"
    assert info["context_length"] == 1048576 and info["block_count"] == 24
    assert info["tensor_types"] == [0, 8, 19, 42] and info["n_tensors"] == 4
    assert info["size_bytes"] == len(data)
    assert info["blocks_present"] == 4 and info["first_block"] == 0 and info["split_count"] is None


def test_inspect_local_gguf_rejects_invalid_file(tmp_path):
    path = tmp_path / "faux.gguf"
    path.write_bytes(b"NOTGGUF123")
    with pytest.raises(model_compat.GgufError, match="GGUF"):
        asyncio.run(model_compat.inspect_gguf_file(path))


def test_inspect_remote_gguf_uses_range_requests(monkeypatch):
    data = make_gguf(arch="inkling2_loop", tensor_types=(8, 42))
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("range", ""))
        start_s, end_s = seen[-1].split("=")[1].split("-")
        start, end = int(start_s), min(int(end_s), len(data) - 1)
        return httpx.Response(
            206,
            content=data[start : end + 1],
            headers={"Content-Range": f"bytes {start}-{end}/{len(data)}"},
        )

    monkeypatch.setattr(model_compat, "_is_forbidden_ip_or_host", lambda host: False)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await model_compat.inspect_gguf_url("https://huggingface.co/a/b/resolve/main/m.gguf", client=client)

    info = asyncio.run(run())
    assert info["architecture"] == "inkling2_loop" and info["tensor_types"] == [8, 42]
    assert info["size_bytes"] == len(data)
    assert seen and all(r.startswith("bytes=") for r in seen)


def test_check_url_compat_handles_missing_range_support(monkeypatch):
    system = _system()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "huggingface.co":
            assert request.headers.get("range")
            return httpx.Response(200, content=b"GGUF...")  # pas de 206 : lecture partielle refusée
        raise AssertionError(request.url)

    real_client = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(model_compat.httpx, "AsyncClient", factory)
    monkeypatch.setattr(model_compat, "get_system_info", lambda: system)
    monkeypatch.setattr(model_compat, "_is_forbidden_ip_or_host", lambda host: False)
    result = asyncio.run(
        model_compat.check_url_compat(
            "https://huggingface.co/a/b/resolve/main/m.gguf", filename="m.gguf", size_bytes=4 * GIB
        )
    )
    assert result["level"] == "ok"
    assert "non analysé" in _texts(result)
    assert result["model"]["summary"] == ""


def test_assess_bad_when_model_exceeds_ram():
    result = model_compat.assess_compatibility(filename="gros.gguf", size_bytes=15 * GIB, system=_system())
    assert result["level"] == "bad"
    assert "Trop volumineux pour la RAM" in _texts(result)


def test_assess_warn_when_ram_is_tight():
    result = model_compat.assess_compatibility(filename="moyen.gguf", size_bytes=12 * GIB, system=_system())
    assert result["level"] == "warn"
    assert "grande partie" in _texts(result)


def test_assess_bad_when_disk_is_full():
    result = model_compat.assess_compatibility(
        filename="m.gguf", size_bytes=4 * GIB, system=_system(disk_free_bytes=2 * GIB)
    )
    assert result["level"] == "bad"
    assert "Espace disque insuffisant" in _texts(result)


def test_assess_ok_with_available_ram_note():
    result = model_compat.assess_compatibility(
        filename="petit.gguf", size_bytes=4 * GIB, system=_system(ram_available_bytes=1 * GIB)
    )
    assert result["level"] == "ok"
    assert "RAM disponible actuellement" in _texts(result)
    assert "absent" not in _texts(result)


def test_assess_old_runtime_cannot_load_inkling2():
    gguf = {"architecture": "inkling2_loop", "block_count": 24, "context_length": 1048576, "tensor_types": [0, 8, 42]}
    result = model_compat.assess_gguf(
        filename="Inkling.gguf", size_bytes=7 * GIB, gguf=gguf, system=_system(llama_cpp_version="0.3.2")
    )
    text = _texts(result)
    assert result["level"] == "bad"
    assert "inkling2_loop" in text and "0.3.38" in text and "Q2_0" in text
    assert result["model"]["summary"] == "GGUF : architecture inkling2_loop • 24 couches • contexte 1 048 576 tokens"


def test_assess_new_runtime_supports_inkling2():
    gguf = {"architecture": "inkling2_loop", "block_count": 24, "context_length": 1048576, "tensor_types": [0, 8, 42]}
    result = model_compat.assess_gguf(filename="Inkling.gguf", size_bytes=7 * GIB, gguf=gguf, system=_system())
    text = _texts(result)
    assert result["level"] == "ok"
    assert "Architecture `inkling2_loop` prise en charge" in text
    assert "Q2_0 (42)" in text


def test_assess_classic_gguf_is_ok_without_specific_arch_rule():
    gguf = {"architecture": "llama", "block_count": 16, "context_length": 8192, "tensor_types": [0, 12, 14]}
    result = model_compat.assess_gguf(
        filename="Llama.gguf", size_bytes=2 * GIB, gguf=gguf, system=_system(llama_cpp_version="0.3.2")
    )
    assert result["level"] == "ok"
    assert "non vérifiée automatiquement" in _texts(result)


def test_assess_warns_when_llama_cpp_missing():
    result = model_compat.assess_compatibility(
        filename="m.gguf", size_bytes=2 * GIB, system=_system(llama_cpp_version=None, gguf_ready=False)
    )
    assert result["level"] == "warn"
    assert "llama-cpp-python" in _texts(result)


def test_assess_bad_when_gguf_is_malformed():
    result = model_compat.assess_compatibility(
        filename="m.gguf", size_bytes=2 * GIB, gguf_error="ce fichier n'est pas un GGUF valide", system=_system()
    )
    assert result["level"] == "bad"
    assert "illisible ou invalide" in _texts(result)


def test_assess_non_gguf_only_checks_resources():
    result = model_compat.assess_compatibility(filename="model.safetensors", size_bytes=2 * GIB, system=_system())
    assert result["level"] == "ok"
    assert "llama-cpp-python" not in _texts(result)
    assert "GPU" not in _texts(result)


def test_assess_reports_gpu_fit_when_engine_supports_offload():
    system = _system(
        gpus=[{"name": "GPU Test", "vram_bytes": 8 * GIB, "driver": ""}],
        gpu_offload_supported=True,
    )
    result = model_compat.assess_compatibility(filename="petit.gguf", size_bytes=4 * GIB, system=system)
    assert result["level"] == "ok"
    assert "compatible avec la mémoire du GPU GPU Test" in _texts(result)


def test_assess_reports_partial_gpu_when_model_exceeds_vram():
    system = _system(
        gpus=[{"name": "GPU Test", "vram_bytes": 4 * GIB, "driver": ""}],
        gpu_offload_supported=True,
    )
    result = model_compat.assess_compatibility(filename="moyen.gguf", size_bytes=8 * GIB, system=system)
    assert result["level"] == "ok"
    assert "dépasse la mémoire du GPU GPU Test" in _texts(result)
    assert _levels(result) == {"ok", "info"}


def test_assess_reports_gpu_with_cpu_only_engine():
    system = _system(
        gpus=[{"name": "GPU Test", "vram_bytes": 4 * GIB, "driver": ""}],
        gpu_offload_supported=False,
    )
    result = model_compat.assess_compatibility(filename="petit.gguf", size_bytes=2 * GIB, system=system)
    assert result["level"] == "ok"
    assert "GPU Test" in _texts(result) and "sans accélération GPU" in _texts(result)


def test_detect_gpus_caches_probe_and_returns_copies(monkeypatch):
    calls = []
    monkeypatch.setattr(model_compat, "_GPU_CACHE", None)
    monkeypatch.setattr(
        model_compat,
        "_probe_gpus",
        lambda: calls.append(1) or [{"name": "GPU Test", "vram_bytes": 4 * GIB, "driver": ""}],
    )
    first = model_compat.detect_gpus()
    second = model_compat.detect_gpus()
    assert first == second and len(calls) == 1
    first[0]["name"] = "modifié"
    assert model_compat.detect_gpus()[0]["name"] == "GPU Test"


def test_llama_gpu_support_is_false_when_engine_missing(monkeypatch):
    monkeypatch.setattr(model_compat.importlib.util, "find_spec", lambda name: None)
    assert model_compat.llama_gpu_support() is False


def test_incomplete_mtp_only_file_is_flagged(tmp_path):
    data = make_gguf(
        arch="qwen4exp",
        tensor_types=(30, 30, 0),
        names=("blk.40.nextn.hc_head_up.weight", "blk.40.attn_q.weight", "output.weight"),
        block_count=41,
    )
    path = tmp_path / "mtp-modele.gguf"
    path.write_bytes(data)
    gguf = asyncio.run(model_compat.inspect_gguf_file(path))
    assert gguf["blocks_present"] == 1 and gguf["first_block"] == 40
    result = model_compat.assess_gguf(
        filename=path.name, size_bytes=2 * GIB, gguf=gguf, system=_system(llama_cpp_version="0.3.39")
    )
    text = _texts(result)
    assert result["level"] == "bad"
    assert "Fichier incomplet" in text and "couche 40 est présente sur 41" in text and "MTP" in text


def test_split_model_shard_is_not_flagged_incomplete(tmp_path):
    data = make_gguf(
        tensor_types=(0,),
        names=("blk.0.weight",),
        block_count=24,
        extra_kvs=(_kv("split.count", 4, struct.pack("<I", 2)), _kv("split.no", 4, struct.pack("<I", 1))),
    )
    path = tmp_path / "modele-00002-of-00002.gguf"
    path.write_bytes(data)
    gguf = asyncio.run(model_compat.inspect_gguf_file(path))
    assert gguf["split_count"] == 2
    result = model_compat.assess_gguf(filename=path.name, size_bytes=2 * GIB, gguf=gguf, system=_system())
    text = _texts(result)
    assert result["level"] == "ok"
    assert "découpé en 2 fichiers" in text and "incomplet" not in text


def test_qwen4exp_requires_recent_runtime():
    gguf = {
        "architecture": "qwen4exp",
        "block_count": 41,
        "context_length": 1048576,
        "tensor_types": [0, 30],
        "blocks_present": 41,
        "first_block": 0,
    }
    old = model_compat.assess_gguf(
        filename="Qwen4.gguf", size_bytes=2 * GIB, gguf=gguf, system=_system(llama_cpp_version="0.3.38")
    )
    assert old["level"] == "bad" and "qwen4exp" in _texts(old) and "0.3.39" in _texts(old)
    new = model_compat.assess_gguf(
        filename="Qwen4.gguf", size_bytes=2 * GIB, gguf=gguf, system=_system(llama_cpp_version="0.3.39")
    )
    assert new["level"] == "ok" and "Architecture `qwen4exp` prise en charge" in _texts(new)


def test_version_tuple_parsing():
    assert model_compat._version_tuple("0.3.38") == (0, 3, 38)
    assert model_compat._version_tuple("0.3.2") == (0, 3, 2)
    assert model_compat._version_tuple("0.3.38-hip") == (0, 3, 38)
    assert model_compat._version_tuple(None) is None
    assert model_compat._version_tuple("installé") is None


def test_check_local_file_sync_reuses_cached_header(tmp_path, monkeypatch):
    path = tmp_path / "m.gguf"
    path.write_bytes(make_gguf(arch="llama"))
    calls = 0
    real_inspect = model_compat.inspect_gguf_file

    async def counting(p):
        nonlocal calls
        calls += 1
        return await real_inspect(p)

    monkeypatch.setattr(model_compat, "inspect_gguf_file", counting)
    monkeypatch.setattr(model_compat, "_GGUF_HEADER_CACHE", {})
    first = model_compat.check_local_file_sync(path, system=_system())
    second = model_compat.check_local_file_sync(path, system=_system())
    assert first["level"] == "ok" and second["level"] == "ok"
    assert "architecture llama" in second["model"]["summary"]
    assert calls == 1
