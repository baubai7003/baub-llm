import asyncio
import ipaddress
import itertools
import socket
from pathlib import Path

import httpx
import pytest

import model_downloader
import storage


@pytest.fixture(autouse=True)
def fake_dns(monkeypatch):
    """Deterministic DNS for the SSRF checks (no real network involved)."""
    real_getaddrinfo = socket.getaddrinfo
    public = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))]
    local = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 0))]

    def fake_getaddrinfo(host, port, *args, **kwargs):
        h = str(host)
        if h in ("huggingface.co", "www.huggingface.co", "hf.co", "github.com", "raw.githubusercontent.com"):
            return public
        if h in ("localhost", "localhost.localdomain") or h.endswith((".local", ".example")):
            return local
        try:
            ipaddress.ip_address(h)
        except ValueError:
            raise socket.gaierror("hôte inconnu") from None
        return real_getaddrinfo(host, port, *args, **kwargs)

    monkeypatch.setattr(model_downloader.socket, "getaddrinfo", fake_getaddrinfo)


def _patch_httpx(monkeypatch, handler):
    real_client = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(model_downloader.httpx, "AsyncClient", factory)


def test_sanitize_filename_strips_paths_and_queries():
    assert model_downloader.sanitize_filename("modele.gguf?download=1") == "modele.gguf"
    assert model_downloader.sanitize_filename("../../evil.gguf") == "evil.gguf"
    for bad in ("", "..", ".cache", "/"):
        with pytest.raises(model_downloader.DownloadError):
            model_downloader.sanitize_filename(bad)


def test_private_addresses_are_forbidden():
    for host in ("127.0.0.1", "192.168.1.20", "10.0.0.5", "169.254.1.1", "localhost", "pc.local"):
        assert model_downloader._is_forbidden_ip_or_host(host), host
    assert not model_downloader._is_forbidden_ip_or_host("8.8.8.8")


def test_direct_url_normalization_for_huggingface_and_github():
    url, source = model_downloader.normalize_direct_download_url(
        "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/blob/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf"
    )
    assert source == "huggingface"
    assert url == "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf"

    url, source = model_downloader.normalize_direct_download_url("https://github.com/owner/repo/blob/main/model.gguf")
    assert (url, source) == ("https://raw.githubusercontent.com/owner/repo/main/model.gguf", "github")


def test_unsafe_urls_are_rejected():
    for bad in (
        "http://huggingface.co/a/b/resolve/main/m.gguf",
        "https://evil.example/model.gguf",
        "https://localhost/model.gguf",
        "https://127.0.0.1/model.gguf",
        "file:///C:/modele.gguf",
    ):
        with pytest.raises(model_downloader.DownloadError):
            model_downloader.normalize_direct_download_url(bad)


def test_inspect_huggingface_repo_lists_gguf_first(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://huggingface.co/api/models/bartowski/Mon-Modele-GGUF?blobs=true"
        return httpx.Response(
            200,
            json={
                "siblings": [
                    {"rfilename": "README.md"},
                    {"rfilename": "config.json"},
                    {"rfilename": "modele-Q8_0.gguf", "lfs": {"size": 9000}},
                    {"rfilename": "sous/dossier/modele-Q4_K_M.gguf", "size": 5000},
                ]
            },
        )

    _patch_httpx(monkeypatch, handler)
    res = asyncio.run(model_downloader.inspect_model_source("bartowski/Mon-Modele-GGUF"))
    assert res["source"] == "huggingface" and res["repo"] == "bartowski/Mon-Modele-GGUF"
    by_name = {f["name"]: f for f in res["files"]}
    assert list(by_name) == ["modele-Q4_K_M.gguf", "modele-Q8_0.gguf"]
    assert by_name["modele-Q4_K_M.gguf"]["size_bytes"] == 5000
    assert (
        by_name["modele-Q4_K_M.gguf"]["download_url"]
        == "https://huggingface.co/bartowski/Mon-Modele-GGUF/resolve/main/sous/dossier/modele-Q4_K_M.gguf"
    )
    assert by_name["modele-Q8_0.gguf"]["size_bytes"] == 9000


def test_inspect_github_repo_lists_release_assets(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url).startswith("https://api.github.com/repos/owner/repo/releases")
        return httpx.Response(
            200,
            json=[
                {
                    "tag_name": "v1",
                    "assets": [
                        {"name": "notes.txt", "browser_download_url": "https://github.com/owner/repo/releases/download/v1/notes.txt", "size": 1},
                        {"name": "model.gguf", "browser_download_url": "https://github.com/owner/repo/releases/download/v1/model.gguf", "size": 42},
                    ],
                }
            ],
        )

    _patch_httpx(monkeypatch, handler)
    res = asyncio.run(model_downloader.inspect_model_source("https://github.com/owner/repo"))
    assert (res["source"], res["repo"]) == ("github", "owner/repo")
    assert [f["name"] for f in res["files"]] == ["model.gguf", "notes.txt"]
    assert res["files"][0]["size_bytes"] == 42


def test_list_and_delete_local_models(isolated_storage):
    root = storage.MODELS_LOCAL_DIR
    root.mkdir(parents=True, exist_ok=True)
    (root / "a.gguf").write_bytes(b"123")
    (root / ".cache.part").write_bytes(b"x")
    (root / "b.bin").write_bytes(b"12")

    items = model_downloader.list_local_model_files()
    assert [i["filename"] for i in items] == ["a.gguf", "b.bin"]
    assert items[0]["is_gguf"] is True and items[0]["size_bytes"] == 3

    assert model_downloader.delete_local_model_file("a.gguf") is True
    assert model_downloader.delete_local_model_file("a.gguf") is False
    with pytest.raises(model_downloader.DownloadError):
        model_downloader.delete_local_model_file("..")


def test_delete_local_model_file_reports_locked_file(isolated_storage, monkeypatch):
    root = storage.MODELS_LOCAL_DIR
    root.mkdir(parents=True, exist_ok=True)
    (root / "locked.gguf").write_bytes(b"x")
    real_unlink = Path.unlink

    def fake_unlink(self, *args, **kwargs):
        if self.name == "locked.gguf":
            raise PermissionError(13, "fichier utilisé")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fake_unlink)
    with pytest.raises(model_downloader.DownloadError, match="chargé en mémoire"):
        model_downloader.delete_local_model_file("locked.gguf")
    assert (root / "locked.gguf").exists()


def _run_download(handler, start_kwargs=None, on_running=None):
    manager = model_downloader.ModelDownloadManager()

    def factory():
        return httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=True)

    async def scenario():
        kwargs = dict(start_kwargs or {})
        job = manager.start_download(
            "https://huggingface.co/owner/repo/resolve/main/modele.gguf",
            client_factory=factory,
            **kwargs,
        )
        if on_running:
            await on_running(manager, job["id"])
        for _ in range(300):
            if manager.jobs[job["id"]]["status"] not in ("queued", "downloading"):
                break
            await asyncio.sleep(0.01)
        return job["id"]

    job_id = asyncio.run(scenario())
    return manager.jobs[job_id]


def test_download_success_registers_the_gguf_model(isolated_storage):
    payload = b"GGUF" + b"0" * 100
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        return httpx.Response(200, content=payload, headers={"content-length": str(len(payload))})

    job = _run_download(handler)
    assert seen["url"] == "https://huggingface.co/owner/repo/resolve/main/modele.gguf"
    assert job["status"] == "completed" and job["progress"] == 100
    assert job["downloaded_bytes"] == len(payload)
    assert (storage.MODELS_LOCAL_DIR / "modele.gguf").read_bytes() == payload
    assert not list(storage.MODELS_LOCAL_DIR.glob("*.part"))
    registered = [m for m in storage.get_models() if m["model_name"] == "modele.gguf"]
    assert len(registered) == 1 and registered[0]["provider"] == "local_gguf"


def test_download_http_error_cleans_up(isolated_storage):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    job = _run_download(handler)
    assert job["status"] == "error" and "404" in job["error"]
    assert not list(storage.MODELS_LOCAL_DIR.iterdir())


def test_download_blocks_redirect_to_forbidden_host(isolated_storage):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "huggingface.co":
            return httpx.Response(302, headers={"location": "http://127.0.0.1:8080/secret"})
        return httpx.Response(200, content=b"secret")

    job = _run_download(handler)
    assert job["status"] == "error" and "Redirection bloquée" in job["error"]
    assert not list(storage.MODELS_LOCAL_DIR.iterdir())


class _SlowStream(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield b"x" * 1024
        await asyncio.sleep(30)
        yield b"y" * 1024


def test_download_can_be_cancelled(isolated_storage, monkeypatch):
    monkeypatch.setattr(model_downloader, "CHUNK_SIZE", 64)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_SlowStream())

    async def on_running(manager, job_id):
        for _ in range(200):
            if manager.jobs[job_id]["downloaded_bytes"] > 0:
                break
            await asyncio.sleep(0.01)
        assert manager.jobs[job_id]["status"] == "downloading"
        manager.cancel_download(job_id)
        await asyncio.sleep(0.05)

    job = _run_download(handler, on_running=on_running)
    assert job["status"] == "cancelled" and "relancez" in job["error"]
    part = storage.MODELS_LOCAL_DIR / ".modele.gguf.part"
    assert part.is_file() and part.stat().st_size == 1024


def test_download_resumes_with_range_header_after_interruption(isolated_storage):
    payload = b"GGUF" + bytes(range(250))
    part = storage.MODELS_LOCAL_DIR / ".modele.gguf.part"
    part.write_bytes(payload[:120])
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["range"] = request.headers.get("range")
        remaining = payload[120:]
        return httpx.Response(
            206,
            content=remaining,
            headers={"content-range": f"bytes 120-{len(payload) - 1}/{len(payload)}"},
        )

    job = _run_download(handler)
    assert seen["range"] == "bytes=120-"
    assert job["status"] == "completed" and job["progress"] == 100
    assert job["resumed_from_bytes"] == 120
    assert job["downloaded_bytes"] == len(payload) and job["total_bytes"] == len(payload)
    assert (storage.MODELS_LOCAL_DIR / "modele.gguf").read_bytes() == payload
    assert not part.exists()


def test_download_restarts_when_server_ignores_range(isolated_storage):
    payload = b"GGUF" + b"1" * 80
    part = storage.MODELS_LOCAL_DIR / ".modele.gguf.part"
    part.write_bytes(b"x" * 15)
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("range"))
        return httpx.Response(200, content=payload)

    job = _run_download(handler)
    assert seen == ["bytes=15-"]
    assert job["status"] == "completed" and job["resumed_from_bytes"] == 0
    assert (storage.MODELS_LOCAL_DIR / "modele.gguf").read_bytes() == payload


def test_download_restarts_when_range_not_satisfiable(isolated_storage):
    payload = b"GGUF" + b"2" * 40
    part = storage.MODELS_LOCAL_DIR / ".modele.gguf.part"
    part.write_bytes(b"x" * 500)
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("range"))
        if request.headers.get("range"):
            return httpx.Response(416, headers={"content-range": f"bytes */{len(payload)}"})
        return httpx.Response(200, content=payload)

    job = _run_download(handler)
    assert seen == ["bytes=500-", None]
    assert job["status"] == "completed" and job["resumed_from_bytes"] == 0
    assert (storage.MODELS_LOCAL_DIR / "modele.gguf").read_bytes() == payload


def test_download_finalizes_when_part_is_already_complete(isolated_storage):
    payload = b"GGUF" + b"3" * 30
    part = storage.MODELS_LOCAL_DIR / ".modele.gguf.part"
    part.write_bytes(payload)
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("range"))
        return httpx.Response(416, headers={"content-range": f"bytes */{len(payload)}"})

    job = _run_download(handler)
    assert seen == [f"bytes={len(payload)}-"]
    assert job["status"] == "completed" and job["progress"] == 100
    assert (storage.MODELS_LOCAL_DIR / "modele.gguf").read_bytes() == payload
    assert not part.exists()


class _BrokenStream(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield b"a" * 64
        raise httpx.ReadError("connexion coupée")


def test_network_error_keeps_partial_file_for_next_attempt(isolated_storage, monkeypatch):
    monkeypatch.setattr(model_downloader, "CHUNK_SIZE", 64)
    payload = b"a" * 64 + b"b" * 64
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.headers.get("range"))
        if len(calls) == 1:
            return httpx.Response(200, stream=_BrokenStream())
        return httpx.Response(
            206,
            content=payload[64:],
            headers={"content-range": f"bytes 64-{len(payload) - 1}/{len(payload)}"},
        )

    manager = model_downloader.ModelDownloadManager()

    def factory():
        return httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=True)

    async def scenario():
        first = manager.start_download(
            "https://huggingface.co/owner/repo/resolve/main/modele.gguf", client_factory=factory
        )
        for _ in range(300):
            if manager.jobs[first["id"]]["status"] not in ("queued", "downloading"):
                break
            await asyncio.sleep(0.01)
        assert manager.jobs[first["id"]]["status"] == "error"
        part = storage.MODELS_LOCAL_DIR / ".modele.gguf.part"
        assert part.is_file() and part.stat().st_size == 64

        second = manager.start_download(
            "https://huggingface.co/owner/repo/resolve/main/modele.gguf", client_factory=factory
        )
        for _ in range(300):
            if manager.jobs[second["id"]]["status"] not in ("queued", "downloading"):
                break
            await asyncio.sleep(0.01)
        return manager.jobs[second["id"]]

    job = asyncio.run(scenario())
    assert calls == [None, "bytes=64-"]
    assert job["status"] == "completed" and job["resumed_from_bytes"] == 64
    assert (storage.MODELS_LOCAL_DIR / "modele.gguf").read_bytes() == payload


def test_start_download_rejects_duplicate_active_file(isolated_storage):
    manager = model_downloader.ModelDownloadManager()
    manager.jobs["old"] = {"filename": "modele.gguf", "status": "downloading"}
    with pytest.raises(model_downloader.DownloadError, match="déjà en cours"):
        asyncio.run(
            manager.start_download("https://huggingface.co/owner/repo/resolve/main/modele.gguf")
        )


def _write_download_records(records):
    storage.write_json(storage.DATA_DIR / "downloads.json", records)


def test_reconcile_keeps_resumable_parts_and_deletes_orphans(isolated_storage):
    root = storage.MODELS_LOCAL_DIR
    root.mkdir(parents=True, exist_ok=True)
    (root / ".garde.gguf.part").write_bytes(b"x" * 10)
    (root / ".orphelin.gguf.part").write_bytes(b"x")
    (root / ".legacy.gguf.abcd1234.part").write_bytes(b"x")
    (root / "modele.gguf").write_bytes(b"GGUF")
    _write_download_records(
        [
            {
                "filename": "garde.gguf",
                "url": "https://huggingface.co/owner/repo/resolve/main/garde.gguf",
                "source": "huggingface",
                "auto_register": False,
                "total_bytes": 100,
                "created_at": "2026-01-01T10:00:00",
            },
            {"filename": "disparu.gguf", "url": "https://huggingface.co/o/r/resolve/main/disparu.gguf"},
        ]
    )

    manager = model_downloader.ModelDownloadManager()
    manager.reconcile_partial_downloads()
    assert sorted(p.name for p in root.iterdir()) == [".garde.gguf.part", "modele.gguf"]
    saved = storage.read_json(storage.DATA_DIR / "downloads.json", [])
    assert [r["filename"] for r in saved] == ["garde.gguf"]

    incomplete = manager.list_incomplete_downloads()
    assert len(incomplete) == 1
    item = incomplete[0]
    assert item["filename"] == "garde.gguf" and item["size_bytes"] == 10
    assert item["total_bytes"] == 100 and item["progress"] == 10
    assert item["auto_register"] is False
    assert item["url"] == "https://huggingface.co/owner/repo/resolve/main/garde.gguf"


def test_incomplete_download_resumes_after_restart(isolated_storage, monkeypatch):
    monkeypatch.setattr(model_downloader, "CHUNK_SIZE", 64)
    payload = b"a" * 64 + b"b" * 64
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.headers.get("range"))
        if not request.headers.get("range"):
            return httpx.Response(200, stream=_BrokenStream())
        return httpx.Response(
            206,
            content=payload[64:],
            headers={"content-range": f"bytes 64-{len(payload) - 1}/{len(payload)}"},
        )

    def factory():
        return httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=True)

    first_manager = model_downloader.ModelDownloadManager()

    async def first_run():
        job = first_manager.start_download(
            "https://huggingface.co/owner/repo/resolve/main/modele.gguf", client_factory=factory
        )
        for _ in range(300):
            if first_manager.jobs[job["id"]]["status"] not in ("queued", "downloading"):
                break
            await asyncio.sleep(0.01)
        return first_manager.jobs[job["id"]]

    job = asyncio.run(first_run())
    assert job["status"] == "error"
    incomplete = first_manager.list_incomplete_downloads()
    assert len(incomplete) == 1 and incomplete[0]["size_bytes"] == 64

    # « redémarrage » : nouveau gestionnaire + réconciliation au démarrage
    second_manager = model_downloader.ModelDownloadManager()
    second_manager.reconcile_partial_downloads()
    restored = second_manager.list_incomplete_downloads()
    assert [i["filename"] for i in restored] == ["modele.gguf"]

    async def second_run():
        saved = restored[0]
        job2 = second_manager.start_download(
            saved["url"],
            filename=saved["filename"],
            auto_register=saved["auto_register"],
            client_factory=factory,
        )
        for _ in range(300):
            if second_manager.jobs[job2["id"]]["status"] not in ("queued", "downloading"):
                break
            await asyncio.sleep(0.01)
        return second_manager.jobs[job2["id"]]

    job2 = asyncio.run(second_run())
    assert calls == [None, "bytes=64-"]
    assert job2["status"] == "completed" and job2["resumed_from_bytes"] == 64
    assert (storage.MODELS_LOCAL_DIR / "modele.gguf").read_bytes() == payload
    assert second_manager.list_incomplete_downloads() == []
    assert storage.read_json(storage.DATA_DIR / "downloads.json", []) == []


def test_discard_incomplete_download_removes_part_and_record(isolated_storage):
    root = storage.MODELS_LOCAL_DIR
    root.mkdir(parents=True, exist_ok=True)
    (root / ".modele.gguf.part").write_bytes(b"x" * 5)
    _write_download_records(
        [{"filename": "modele.gguf", "url": "https://huggingface.co/o/r/resolve/main/modele.gguf"}]
    )
    manager = model_downloader.ModelDownloadManager()

    assert manager.discard_incomplete_download("modele.gguf") is True
    assert not (root / ".modele.gguf.part").exists()
    assert storage.read_json(storage.DATA_DIR / "downloads.json", []) == []
    assert manager.discard_incomplete_download("modele.gguf") is False

    (root / ".actif.gguf.part").write_bytes(b"x")
    manager.jobs["run"] = {"filename": "actif.gguf", "status": "downloading"}
    with pytest.raises(model_downloader.DownloadError, match="en cours"):
        manager.discard_incomplete_download("actif.gguf")
    assert (root / ".actif.gguf.part").exists()
    with pytest.raises(model_downloader.DownloadError):
        manager.discard_incomplete_download("..")


class _ChunkStream(httpx.AsyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk
            await asyncio.sleep(0)


def test_download_reports_speed_and_eta(isolated_storage, monkeypatch):
    monkeypatch.setattr(model_downloader, "CHUNK_SIZE", 64)
    ticks = itertools.count()
    monkeypatch.setattr(model_downloader, "_monotonic", lambda: float(next(ticks)))
    payload = b"G" * 320

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=payload, headers={"content-length": str(len(payload))})

    job = _run_download(handler)
    assert job["status"] == "completed" and job["progress"] == 100
    assert job["speed_bps"] == pytest.approx(64.0)
    assert job["eta_seconds"] == 0


def test_download_speed_without_total_has_no_eta(isolated_storage, monkeypatch):
    monkeypatch.setattr(model_downloader, "CHUNK_SIZE", 64)
    ticks = itertools.count()
    monkeypatch.setattr(model_downloader, "_monotonic", lambda: float(next(ticks)))

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_ChunkStream([b"a" * 64, b"b" * 64, b"c" * 64]))

    job = _run_download(handler)
    assert job["status"] == "completed"
    assert job["total_bytes"] is None
    assert job["speed_bps"] == pytest.approx(64.0)
    assert job["eta_seconds"] is None
