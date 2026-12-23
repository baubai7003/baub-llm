"""Dictée vocale hors-ligne : micro (sounddevice) et transcription locale (whisper.cpp)."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

import httpx

import storage

log = logging.getLogger("baub.voice")

SAMPLE_RATE = 16000
MAX_RECORDING_SECONDS = 120
MIN_RECORDING_SECONDS = 0.3
MIN_SPEECH_RMS = 0.003
DEFAULT_MODEL = "small"
DEFAULT_LANGUAGE = "fr"
LANGUAGES = ("fr", "en", "auto")

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "small": {
        "label": "Small (précis)",
        "filename": "ggml-small-q5_1.bin",
        "url": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small-q5_1.bin",
        "size_bytes": 190085487,
        "sha256": "ae85e4a935d7a567bd102fe55afc16bb595bdb618e11b2fc7591bc08120411bb",
    },
    "base": {
        "label": "Base (rapide)",
        "filename": "ggml-base-q5_1.bin",
        "url": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base-q5_1.bin",
        "size_bytes": 59707625,
        "sha256": "422f1ae452ade6f30a004d7e5c6a43195e4433bc370bf23fac9cc591f01a8898",
    },
}


class VoiceError(ValueError):
    """Erreur de dictée vocale affichable telle quelle à l'utilisateur."""


def normalize_model(model_key: Any) -> str:
    key = str(model_key or "").strip().lower()
    return key if key in MODEL_SPECS else DEFAULT_MODEL


def _require_model(model_key: Any) -> str:
    key = str(model_key or "").strip().lower()
    if key not in MODEL_SPECS:
        raise VoiceError("Modèle de dictée inconnu.")
    return key


def normalize_language(language: Any) -> str:
    lang = str(language or "").strip().lower()
    return lang if lang in LANGUAGES else DEFAULT_LANGUAGE


def voice_dir() -> Path:
    return storage.DATA_DIR / "voice"


def model_path(model_key: Any) -> Path:
    key = normalize_model(model_key)
    return voice_dir() / MODEL_SPECS[key]["filename"]


def _model_ready(model_key: str) -> bool:
    try:
        path = model_path(model_key)
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def engine_available() -> bool:
    return _module_available("pywhispercpp") and _module_available("numpy")


def audio_available() -> bool:
    return _module_available("sounddevice")


def _import_sounddevice():
    import sounddevice as sd

    return sd


def _make_http_client() -> httpx.Client:
    return httpx.Client(follow_redirects=True, timeout=httpx.Timeout(60.0, connect=20.0))


def _thread_count() -> int:
    return max(2, min(os.cpu_count() or 4, 8))


_MIC_CACHE: dict[str, Any] | None = None
_MIC_LOCK = threading.Lock()


def _probe_microphone() -> dict[str, Any]:
    if not audio_available():
        return {"available": False, "name": "", "error": "Module d'enregistrement audio indisponible."}
    try:
        sd = _import_sounddevice()
        info = sd.query_devices(kind="input")
        name = str(info.get("name") or "Microphone")
        return {"available": True, "name": name, "error": ""}
    except Exception:
        log.debug("Aucun microphone détecté", exc_info=True)
        return {"available": False, "name": "", "error": "Aucun microphone détecté sur ce PC."}


def detect_microphone() -> dict[str, Any]:
    global _MIC_CACHE
    with _MIC_LOCK:
        if _MIC_CACHE is None:
            _MIC_CACHE = _probe_microphone()
        return dict(_MIC_CACHE)


def _reset_microphone_cache() -> None:
    global _MIC_CACHE
    with _MIC_LOCK:
        _MIC_CACHE = None


class _Recorder:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.active = False
        self.chunks: list[Any] = []
        self.stream: Any = None
        self.started_at = 0.0
        self.mic_name = ""


_recorder = _Recorder()

_model_cache: dict[str, tuple[float, Any]] = {}
_model_cache_lock = threading.Lock()
_transcribe_lock = threading.Lock()


def start_recording(model_key: Any = None) -> None:
    if not engine_available():
        raise VoiceError("Le moteur de dictée vocale n'est pas installé sur ce PC.")
    key = normalize_model(model_key)
    if not _model_ready(key):
        label = MODEL_SPECS[key]["label"]
        raise VoiceError(f"Le modèle de dictée « {label} » n'est pas encore téléchargé.")
    if not audio_available():
        raise VoiceError("Le module d'enregistrement audio n'est pas installé sur ce PC.")
    with _recorder.lock:
        if _recorder.active:
            raise VoiceError("Un enregistrement est déjà en cours.")
        sd = _import_sounddevice()
        try:
            info = sd.query_devices(kind="input")
            mic_name = str(info.get("name") or "Microphone")
        except Exception as exc:
            _reset_microphone_cache()
            raise VoiceError("Aucun microphone détecté sur ce PC.") from exc
        max_frames = int(MAX_RECORDING_SECONDS * SAMPLE_RATE)
        chunks: list[Any] = []
        state = {"frames": 0}

        def callback(indata, frames, time_info, status) -> None:
            if status:
                log.debug("Statut du microphone : %s", status)
            remaining = max_frames - state["frames"]
            if remaining <= 0:
                return
            if frames > remaining:
                chunks.append(indata[:remaining].copy())
                state["frames"] += remaining
            else:
                chunks.append(indata.copy())
                state["frames"] += frames

        try:
            stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                callback=callback,
            )
            stream.start()
        except Exception as exc:
            _reset_microphone_cache()
            raise VoiceError(f"Impossible d'accéder au microphone : {exc}") from exc
        _recorder.active = True
        _recorder.chunks = chunks
        _recorder.stream = stream
        _recorder.started_at = time.monotonic()
        _recorder.mic_name = mic_name


def _stop_stream() -> tuple[list[Any], float]:
    with _recorder.lock:
        if not _recorder.active:
            raise VoiceError("Aucun enregistrement en cours.")
        stream = _recorder.stream
        chunks = _recorder.chunks
        started = _recorder.started_at
        _recorder.active = False
        _recorder.stream = None
        _recorder.chunks = []
        _recorder.started_at = 0.0
        try:
            if stream is not None:
                stream.stop()
                stream.close()
        except Exception:
            log.debug("Arrêt du flux microphone impossible", exc_info=True)
    return chunks, max(0.0, time.monotonic() - started)


def cancel_recording() -> bool:
    if not _recorder.active:
        return False
    try:
        _stop_stream()
    except VoiceError:
        return False
    return True


def is_recording() -> bool:
    return _recorder.active


def _has_speech(audio: Any) -> bool:
    import numpy as np

    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size < int(MIN_RECORDING_SECONDS * SAMPLE_RATE):
        return False
    rms = float(np.sqrt(np.mean(np.square(arr))))
    return rms >= MIN_SPEECH_RMS


def _get_model(model_key: str, path: Path) -> Any:
    mtime = path.stat().st_mtime
    with _model_cache_lock:
        cached = _model_cache.get(model_key)
        if cached is not None and cached[0] == mtime:
            return cached[1]
    from pywhispercpp.model import Model

    try:
        model = Model(
            str(path),
            n_threads=_thread_count(),
            print_progress=False,
            redirect_whispercpp_logs_to=None,
        )
    except Exception as exc:
        raise VoiceError(f"Chargement du modèle de dictée impossible : {exc}") from exc
    with _model_cache_lock:
        _model_cache.clear()
        _model_cache[model_key] = (mtime, model)
    return model


def transcribe_audio(audio: Any, model_key: Any = DEFAULT_MODEL, language: Any = DEFAULT_LANGUAGE) -> str:
    key = normalize_model(model_key)
    lang = normalize_language(language)
    if not _model_ready(key):
        label = MODEL_SPECS[key]["label"]
        raise VoiceError(f"Le modèle de dictée « {label} » n'est pas encore téléchargé.")
    if not engine_available():
        raise VoiceError("Le moteur de dictée vocale n'est pas installé sur ce PC.")
    if not _has_speech(audio):
        return ""
    model = _get_model(key, model_path(key))
    language_param = None if lang == "auto" else lang
    try:
        from pywhispercpp import utils as whisper_utils

        stderr_ctx = whisper_utils.redirect_stderr(to=None)
    except Exception:
        stderr_ctx = contextlib.nullcontext()
    with _transcribe_lock, stderr_ctx:
        try:
            segments = model.transcribe(
                audio,
                language=language_param,
                n_threads=_thread_count(),
                print_progress=False,
            )
        except Exception as exc:
            log.exception("Transcription vocale impossible")
            raise VoiceError(f"La transcription a échoué : {exc}") from exc
    parts = []
    for segment in segments or []:
        text = str(getattr(segment, "text", segment)).strip()
        if text:
            parts.append(text)
    return " ".join(" ".join(parts).split())


def stop_and_transcribe(model_key: Any = None, language: Any = None) -> dict[str, Any]:
    chunks, capture_seconds = _stop_stream()
    import numpy as np

    if chunks:
        audio = np.concatenate(chunks, axis=0).reshape(-1).astype(np.float32, copy=False)
    else:
        audio = np.zeros(0, dtype=np.float32)
    duration = float(audio.size) / SAMPLE_RATE if audio.size else capture_seconds
    if not _has_speech(audio):
        return {
            "text": "",
            "duration_seconds": round(duration, 2),
            "processing_seconds": 0.0,
            "silent": True,
        }
    started = time.monotonic()
    text = transcribe_audio(audio, model_key, language)
    return {
        "text": text,
        "duration_seconds": round(duration, 2),
        "processing_seconds": round(time.monotonic() - started, 2),
        "silent": False,
    }


_download_lock = threading.Lock()
_download: dict[str, Any] = {
    "active": False,
    "model": "",
    "downloaded_bytes": 0,
    "total_bytes": 0,
    "error": "",
}


def _download_snapshot() -> dict[str, Any]:
    with _download_lock:
        snap = dict(_download)
    total = int(snap.get("total_bytes") or 0)
    downloaded = int(snap.get("downloaded_bytes") or 0)
    snap["progress"] = min(100, int(downloaded * 100 / total)) if total else 0
    return snap


def _set_download_progress(written: int) -> None:
    with _download_lock:
        _download["downloaded_bytes"] = written


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _part_path(target: Path) -> Path:
    return target.with_name(target.name + ".part")


def _safe_size(path: Path) -> int:
    try:
        return path.stat().st_size if path.is_file() else 0
    except OSError:
        return 0


def start_model_download(model_key: Any = None) -> bool:
    key = _require_model(model_key or DEFAULT_MODEL)
    spec = MODEL_SPECS[key]
    target = voice_dir() / spec["filename"]
    if _model_ready(key):
        return False
    with _download_lock:
        if _download["active"]:
            if _download["model"] == key:
                return False
            raise VoiceError("Un autre modèle de dictée est déjà en cours de téléchargement.")
        part = _part_path(target)
        existing = _safe_size(part)
        _download.update(
            active=True,
            model=key,
            downloaded_bytes=existing,
            total_bytes=spec["size_bytes"],
            error="",
        )
    thread = threading.Thread(
        target=_download_worker, args=(key,), name="baub-voice-download", daemon=True
    )
    thread.start()
    return True


def _download_worker(model_key: str) -> None:
    spec = MODEL_SPECS[model_key]
    target = voice_dir() / spec["filename"]
    part = _part_path(target)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        existing = _safe_size(part)
        if existing > spec["size_bytes"]:
            part.unlink(missing_ok=True)
            existing = 0
        headers = {"Range": f"bytes={existing}-"} if existing else {}
        with _make_http_client() as client, client.stream("GET", spec["url"], headers=headers) as response:
            if response.status_code == 206 and existing:
                mode, written = "ab", existing
            elif response.status_code in (200, 206):
                mode, written = "wb", 0
            else:
                raise VoiceError(f"Téléchargement impossible (HTTP {response.status_code}).")
            _set_download_progress(written)
            with open(part, mode) as fh:
                for chunk in response.iter_bytes(256 * 1024):
                    if not chunk:
                        continue
                    fh.write(chunk)
                    written += len(chunk)
                    _set_download_progress(written)
        if written != spec["size_bytes"]:
            raise VoiceError(
                f"Téléchargement incomplet ({written} / {spec['size_bytes']} octets). Réessayez."
            )
        if _sha256_file(part).lower() != spec["sha256"].lower():
            part.unlink(missing_ok=True)
            raise VoiceError("Le modèle téléchargé est corrompu (empreinte SHA256 invalide). Réessayez.")
        os.replace(part, target)
        with _download_lock:
            _download.update(
                active=False,
                model=model_key,
                downloaded_bytes=spec["size_bytes"],
                total_bytes=spec["size_bytes"],
                error="",
            )
    except Exception as exc:
        message = (
            str(exc)
            if isinstance(exc, VoiceError)
            else f"Téléchargement du modèle impossible : {exc}"
        )
        log.warning("Téléchargement du modèle de dictée échoué : %s", exc)
        with _download_lock:
            _download.update(
                active=False,
                model=model_key,
                downloaded_bytes=_safe_size(part),
                total_bytes=spec["size_bytes"],
                error=message,
            )


def voice_status(config: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = config if config is not None else storage.get_config()
    model = normalize_model(cfg.get("voice_model"))
    language = normalize_language(cfg.get("voice_language"))
    engine = engine_available()
    audio = audio_available()
    microphone = detect_microphone()
    with _recorder.lock:
        recording = _recorder.active
        elapsed = max(0.0, time.monotonic() - _recorder.started_at) if recording else 0.0
    return {
        "engine_available": engine,
        "audio_available": audio,
        "microphone": microphone,
        "available": engine and audio and bool(microphone.get("available")),
        "model": model,
        "model_label": MODEL_SPECS[model]["label"],
        "model_ready": _model_ready(model),
        "model_size_bytes": MODEL_SPECS[model]["size_bytes"],
        "language": language,
        "recording": recording,
        "recording_elapsed": round(elapsed, 1),
        "download": _download_snapshot(),
        "models": [
            {
                "id": key,
                "label": spec["label"],
                "size_bytes": spec["size_bytes"],
                "ready": _model_ready(key),
            }
            for key, spec in MODEL_SPECS.items()
        ],
    }
