import hashlib
import sys
import time
import types

import httpx
import numpy as np
import pytest

import voice


@pytest.fixture(autouse=True)
def reset_voice_state(isolated_storage):
    with voice._recorder.lock:
        voice._recorder.active = False
        voice._recorder.chunks = []
        voice._recorder.stream = None
        voice._recorder.started_at = 0.0
    with voice._download_lock:
        voice._download.update(active=False, model="", downloaded_bytes=0, total_bytes=0, error="")
    with voice._model_cache_lock:
        voice._model_cache.clear()
    voice._MIC_CACHE = None
    yield
    with voice._recorder.lock:
        voice._recorder.active = False
        voice._recorder.chunks = []
        voice._recorder.stream = None
    with voice._download_lock:
        voice._download.update(active=False, model="", downloaded_bytes=0, total_bytes=0, error="")
    with voice._model_cache_lock:
        voice._model_cache.clear()
    voice._MIC_CACHE = None


class FakeInputStream:
    instances: list["FakeInputStream"] = []

    def __init__(self, *, samplerate, channels, dtype, callback, **_kwargs):
        self.samplerate = samplerate
        self.channels = channels
        self.dtype = dtype
        self.callback = callback
        self.started = False
        self.stopped = False
        self.closed = False
        FakeInputStream.instances.append(self)

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def close(self):
        self.closed = True

    def feed(self, samples):
        arr = np.asarray(samples, dtype=np.float32).reshape(-1, 1)
        self.callback(arr, len(arr), None, None)


class FakeSoundDevice:
    def __init__(self, device_error=None, stream_error=None):
        self.device_error = device_error
        self.stream_error = stream_error

    def query_devices(self, kind="input"):
        if self.device_error:
            raise RuntimeError(self.device_error)
        return {"name": "Micro test"}

    def InputStream(self, **kwargs):
        if self.stream_error:
            raise RuntimeError(self.stream_error)
        return FakeInputStream(**kwargs)


def enable_audio(monkeypatch, fake_sd=None):
    fake_sd = fake_sd or FakeSoundDevice()
    monkeypatch.setattr(voice, "engine_available", lambda: True)
    monkeypatch.setattr(voice, "audio_available", lambda: True)
    monkeypatch.setattr(voice, "_import_sounddevice", lambda: fake_sd)
    voice._MIC_CACHE = None
    FakeInputStream.instances = []
    return fake_sd


def write_model(key="small", content=b"fake-model"):
    path = voice.voice_dir() / voice.MODEL_SPECS[key]["filename"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def install_fake_whisper(monkeypatch, texts=("  Bonjour le monde ", " comment ça va ? ")):
    class FakeSegment:
        def __init__(self, text):
            self.text = text

    class FakeModel:
        instances: list["FakeModel"] = []

        def __init__(self, model, **kwargs):
            self.path = model
            self.kwargs = kwargs
            self.calls = []
            FakeModel.instances.append(self)

        def transcribe(self, audio, **kwargs):
            self.calls.append((audio, kwargs))
            return [FakeSegment(text) for text in texts]

    pkg = types.ModuleType("pywhispercpp")
    model_mod = types.ModuleType("pywhispercpp.model")
    model_mod.Model = FakeModel
    pkg.model = model_mod
    monkeypatch.setitem(sys.modules, "pywhispercpp", pkg)
    monkeypatch.setitem(sys.modules, "pywhispercpp.model", model_mod)
    return FakeModel


def speech(seconds=0.5, amplitude=0.1):
    samples = int(voice.SAMPLE_RATE * seconds)
    t = np.arange(samples, dtype=np.float32) / voice.SAMPLE_RATE
    return (np.sin(2 * np.pi * 220 * t) * amplitude).astype(np.float32)


def wait_download(timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with voice._download_lock:
            if not voice._download["active"]:
                return
        time.sleep(0.01)
    raise AssertionError("le téléchargement ne s'est pas terminé")


def mock_download(monkeypatch, handler):
    def factory():
        return httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)

    monkeypatch.setattr(voice, "_make_http_client", factory)


def test_status_reports_catalog_and_missing_model(monkeypatch):
    enable_audio(monkeypatch)
    status = voice.voice_status({"voice_model": "small", "voice_language": "fr"})
    assert status["available"] is True
    assert status["model"] == "small" and status["model_ready"] is False
    assert status["language"] == "fr" and status["recording"] is False
    assert status["microphone"] == {"available": True, "name": "Micro test", "error": ""}
    assert status["download"]["active"] is False and status["download"]["progress"] == 0
    assert [m["id"] for m in status["models"]] == ["small", "base"]
    assert all(m["ready"] is False for m in status["models"])


def test_status_uses_defaults_and_reports_microphone_error(monkeypatch):
    fake_sd = enable_audio(monkeypatch, FakeSoundDevice(device_error="pas de micro"))
    status = voice.voice_status({})
    assert status["model"] == "small" and status["language"] == "fr"
    assert status["available"] is False
    assert status["microphone"]["available"] is False
    assert "Aucun microphone" in status["microphone"]["error"]
    assert voice._MIC_CACHE is not None
    fake_sd.device_error = None
    assert voice.detect_microphone()["available"] is False


def test_engine_and_audio_availability_checks(monkeypatch):
    monkeypatch.setattr(
        voice.importlib.util,
        "find_spec",
        lambda name: object() if name in {"pywhispercpp", "numpy"} else None,
    )
    assert voice.engine_available() is True
    assert voice.audio_available() is False


def test_start_recording_requires_downloaded_model(monkeypatch):
    enable_audio(monkeypatch)
    with pytest.raises(voice.VoiceError, match="pas encore téléchargé"):
        voice.start_recording("small")


def test_start_recording_requires_audio_module_and_microphone(monkeypatch):
    write_model()
    monkeypatch.setattr(voice, "engine_available", lambda: True)
    monkeypatch.setattr(voice, "audio_available", lambda: False)
    with pytest.raises(voice.VoiceError, match="enregistrement audio"):
        voice.start_recording("small")
    enable_audio(monkeypatch, FakeSoundDevice(device_error="boom"))
    with pytest.raises(voice.VoiceError, match="Aucun microphone"):
        voice.start_recording("small")
    assert voice._MIC_CACHE is None
    enable_audio(monkeypatch, FakeSoundDevice(stream_error="périphérique occupé"))
    with pytest.raises(voice.VoiceError, match="Impossible d'accéder au microphone"):
        voice.start_recording("small")
    assert voice.is_recording() is False


def test_start_recording_requires_engine(monkeypatch):
    write_model()
    enable_audio(monkeypatch)
    monkeypatch.setattr(voice, "engine_available", lambda: False)
    with pytest.raises(voice.VoiceError, match="moteur de dictée"):
        voice.start_recording("small")


def test_record_then_transcribe_joins_segments_and_caches_model(monkeypatch):
    write_model()
    enable_audio(monkeypatch)
    fake_model = install_fake_whisper(monkeypatch)

    voice.start_recording("small")
    stream = FakeInputStream.instances[-1]
    assert stream.started and stream.samplerate == voice.SAMPLE_RATE
    assert stream.channels == 1 and stream.dtype == "float32"
    assert voice.is_recording() is True
    with pytest.raises(voice.VoiceError, match="déjà en cours"):
        voice.start_recording("small")
    stream.feed(speech(0.3))
    stream.feed(speech(0.3))

    result = voice.stop_and_transcribe("small", "fr")
    assert stream.stopped and stream.closed
    assert voice.is_recording() is False
    assert result["silent"] is False
    assert result["text"] == "Bonjour le monde comment ça va ?"
    assert result["duration_seconds"] == pytest.approx(0.6, abs=0.01)
    assert result["processing_seconds"] >= 0
    assert len(fake_model.instances) == 1
    model = fake_model.instances[0]
    assert model.kwargs["print_progress"] is False
    assert model.kwargs["redirect_whispercpp_logs_to"] is None
    audio, kwargs = model.calls[0]
    assert audio.shape == (9600,) and audio.dtype == np.float32
    assert kwargs["language"] == "fr" and kwargs["print_progress"] is False

    assert voice.transcribe_audio(speech(0.5), "small", "en") == "Bonjour le monde comment ça va ?"
    assert len(fake_model.instances) == 1
    assert fake_model.instances[0].calls[-1][1]["language"] == "en"
    voice.transcribe_audio(speech(0.5), "small", "auto")
    assert fake_model.instances[0].calls[-1][1]["language"] is None


def test_silence_and_short_recordings_are_ignored_without_model(monkeypatch):
    write_model()
    enable_audio(monkeypatch)
    fake_model = install_fake_whisper(monkeypatch)

    voice.start_recording("small")
    FakeInputStream.instances[-1].feed(np.zeros(9600, dtype=np.float32))
    silent = voice.stop_and_transcribe("small", "fr")
    assert silent["silent"] is True and silent["text"] == ""
    assert fake_model.instances == []

    voice.start_recording("small")
    FakeInputStream.instances[-1].feed(speech(0.05))
    too_short = voice.stop_and_transcribe("small", "fr")
    assert too_short["silent"] is True and too_short["text"] == ""
    assert fake_model.instances == []


def test_recording_without_chunks_is_silent(monkeypatch):
    write_model()
    enable_audio(monkeypatch)
    fake_model = install_fake_whisper(monkeypatch)
    voice.start_recording("small")
    result = voice.stop_and_transcribe("small", "fr")
    assert result["silent"] is True and result["text"] == ""
    assert fake_model.instances == []


def test_recording_caps_max_duration(monkeypatch):
    write_model()
    enable_audio(monkeypatch)
    install_fake_whisper(monkeypatch)
    monkeypatch.setattr(voice, "MAX_RECORDING_SECONDS", 0.5)

    voice.start_recording("small")
    stream = FakeInputStream.instances[-1]
    stream.feed(speech(0.4))
    stream.feed(speech(0.4))
    result = voice.stop_and_transcribe("small", "fr")
    assert result["duration_seconds"] == pytest.approx(0.5, abs=0.01)


def test_cancel_and_stop_without_recording(monkeypatch):
    write_model()
    enable_audio(monkeypatch)
    assert voice.cancel_recording() is False
    with pytest.raises(voice.VoiceError, match="Aucun enregistrement en cours"):
        voice.stop_and_transcribe("small", "fr")

    voice.start_recording("small")
    stream = FakeInputStream.instances[-1]
    stream.feed(speech(0.5))
    assert voice.cancel_recording() is True
    assert stream.stopped and stream.closed
    assert voice.is_recording() is False
    assert voice.cancel_recording() is False


def test_transcribe_rejects_missing_model(monkeypatch):
    enable_audio(monkeypatch)
    install_fake_whisper(monkeypatch)
    with pytest.raises(voice.VoiceError, match="pas encore téléchargé"):
        voice.transcribe_audio(speech(0.5), "small", "fr")


def test_start_download_rejects_unknown_and_deduplicates(monkeypatch):
    with pytest.raises(voice.VoiceError, match="inconnu"):
        voice.start_model_download("huge")
    write_model("small")
    assert voice.start_model_download("small") is False
    voice.model_path("small").unlink()
    with voice._download_lock:
        voice._download.update(active=True, model="base")
    assert voice.start_model_download("base") is False
    with pytest.raises(voice.VoiceError, match="déjà en cours"):
        voice.start_model_download("small")


def test_download_resumes_part_file_and_verifies_sha256(monkeypatch):
    full = b"0123456789" * 2000
    spec = {
        "label": "Base test",
        "filename": "test-modele.bin",
        "url": "https://example.invalid/test-modele.bin",
        "size_bytes": len(full),
        "sha256": hashlib.sha256(full).hexdigest(),
    }
    monkeypatch.setitem(voice.MODEL_SPECS, "base", spec)
    voice.voice_dir().mkdir(parents=True, exist_ok=True)
    part = voice.voice_dir() / "test-modele.bin.part"
    part.write_bytes(full[:4000])
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("range"))
        start = int(seen[-1].split("=")[1].rstrip("-")) if seen[-1] else 0
        headers = {"Content-Range": f"bytes {start}-{len(full) - 1}/{len(full)}"} if start else {}
        return httpx.Response(206 if start else 200, content=full[start:], headers=headers)

    mock_download(monkeypatch, handler)
    assert voice.start_model_download("base") is True
    wait_download()
    assert seen == ["bytes=4000-"]
    target = voice.voice_dir() / "test-modele.bin"
    assert target.read_bytes() == full and not part.exists()
    status = voice.voice_status({"voice_model": "base", "voice_language": "fr"})
    assert status["model_ready"] is True
    assert status["download"]["active"] is False and status["download"]["error"] == ""
    assert status["download"]["progress"] == 100
    assert [m["ready"] for m in status["models"] if m["id"] == "base"] == [True]


def test_download_restarts_when_server_ignores_range(monkeypatch):
    full = b"abcdefghij" * 100
    spec = {
        "label": "Base test",
        "filename": "test-modele.bin",
        "url": "https://example.invalid/test-modele.bin",
        "size_bytes": len(full),
        "sha256": hashlib.sha256(full).hexdigest(),
    }
    monkeypatch.setitem(voice.MODEL_SPECS, "base", spec)
    voice.voice_dir().mkdir(parents=True, exist_ok=True)
    part = voice.voice_dir() / "test-modele.bin.part"
    part.write_bytes(b"junk")
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("range"))
        return httpx.Response(200, content=full)

    mock_download(monkeypatch, handler)
    voice.start_model_download("base")
    wait_download()
    assert seen == ["bytes=4-"]
    assert (voice.voice_dir() / "test-modele.bin").read_bytes() == full
    assert not part.exists()


def test_download_incomplete_keeps_part_and_resumes(monkeypatch):
    full = b"x" * 3000
    spec = {
        "label": "Base test",
        "filename": "test-modele.bin",
        "url": "https://example.invalid/test-modele.bin",
        "size_bytes": len(full),
        "sha256": hashlib.sha256(full).hexdigest(),
    }
    monkeypatch.setitem(voice.MODEL_SPECS, "base", spec)
    mode = {"cut": True}
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("range"))
        if mode["cut"]:
            return httpx.Response(200, content=full[:1200])
        start = int(seen[-1].split("=")[1].rstrip("-"))
        return httpx.Response(
            206,
            content=full[start:],
            headers={"Content-Range": f"bytes {start}-{len(full) - 1}/{len(full)}"},
        )

    mock_download(monkeypatch, handler)
    voice.start_model_download("base")
    wait_download()
    target = voice.voice_dir() / "test-modele.bin"
    part = voice.voice_dir() / "test-modele.bin.part"
    assert not target.exists() and part.stat().st_size == 1200
    assert "incomplet" in voice._download["error"]
    assert voice._download["downloaded_bytes"] == 1200
    assert voice.voice_status({"voice_model": "base"})["download"]["error"]

    mode["cut"] = False
    voice.start_model_download("base")
    wait_download()
    assert seen[-1] == "bytes=1200-"
    assert target.read_bytes() == full and not part.exists()
    assert voice._download["error"] == ""


def test_download_hash_mismatch_deletes_part(monkeypatch):
    full = b"corrompu" * 100
    spec = {
        "label": "Base test",
        "filename": "test-modele.bin",
        "url": "https://example.invalid/test-modele.bin",
        "size_bytes": len(full),
        "sha256": "0" * 64,
    }
    monkeypatch.setitem(voice.MODEL_SPECS, "base", spec)
    mock_download(monkeypatch, lambda request: httpx.Response(200, content=full))
    voice.start_model_download("base")
    wait_download()
    assert not (voice.voice_dir() / "test-modele.bin").exists()
    assert not (voice.voice_dir() / "test-modele.bin.part").exists()
    assert "SHA256" in voice._download["error"]
    assert voice._download["active"] is False


def test_download_http_error_is_reported(monkeypatch):
    spec = {
        "label": "Base test",
        "filename": "test-modele.bin",
        "url": "https://example.invalid/test-modele.bin",
        "size_bytes": 2000,
        "sha256": "0" * 64,
    }
    monkeypatch.setitem(voice.MODEL_SPECS, "base", spec)
    mock_download(monkeypatch, lambda request: httpx.Response(503, content=b"indisponible"))
    voice.start_model_download("base")
    wait_download()
    assert "HTTP 503" in voice._download["error"]
    assert voice._download["active"] is False
    assert not (voice.voice_dir() / "test-modele.bin").exists()


def test_download_oversized_part_is_discarded(monkeypatch):
    full = b"z" * 100
    spec = {
        "label": "Base test",
        "filename": "test-modele.bin",
        "url": "https://example.invalid/test-modele.bin",
        "size_bytes": len(full),
        "sha256": hashlib.sha256(full).hexdigest(),
    }
    monkeypatch.setitem(voice.MODEL_SPECS, "base", spec)
    voice.voice_dir().mkdir(parents=True, exist_ok=True)
    part = voice.voice_dir() / "test-modele.bin.part"
    part.write_bytes(b"trop-long" * 50)
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("range"))
        return httpx.Response(200, content=full)

    mock_download(monkeypatch, handler)
    voice.start_model_download("base")
    wait_download()
    assert seen == [None]
    assert (voice.voice_dir() / "test-modele.bin").read_bytes() == full


def test_download_progress_snapshot():
    with voice._download_lock:
        voice._download.update(active=True, model="small", downloaded_bytes=50, total_bytes=200, error="")
    snap = voice._download_snapshot()
    assert snap["progress"] == 25
    with voice._download_lock:
        voice._download.update(active=False, model="small", downloaded_bytes=0, total_bytes=0, error="")
    assert voice._download_snapshot()["progress"] == 0
