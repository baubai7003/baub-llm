"""Check whether a local model is likely to run on this PC (RAM, disk, GGUF header, GGUF engine)."""

from __future__ import annotations

import asyncio
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import shutil
import struct
import subprocess
import threading
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

import storage
from model_downloader import DownloadError, _is_forbidden_ip_or_host, normalize_direct_download_url, sanitize_filename

_GGUF_MAX_READ = 16 * 1024 * 1024
_REMOTE_CHUNK_SIZE = 256 * 1024
_GGUF_SCALAR: dict[int, str] = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}
_GGUF_TYPE_NAMES: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    29: "IQ1_M",
    30: "BF16",
    34: "TQ1_0",
    35: "TQ2_0",
    39: "MXFP4",
    40: "NVFP4",
    41: "Q1_0",
    42: "Q2_0",
    43: "F8_E4M3",
}
# Version minimale connue de llama-cpp-python (llama.cpp embarqué) pour ces architectures récentes.
_MIN_LLAMA_CPP_FOR_ARCH: dict[str, tuple[int, ...]] = {
    "inkling2": (0, 3, 38),
    "inkling2_loop": (0, 3, 38),
    "qwen4exp": (0, 3, 39),
}
# Types de tenseurs ggml récents : version minimale de llama-cpp-python qui les gère.
_MIN_LLAMA_CPP_FOR_TYPE: dict[int, tuple[int, ...]] = {
    39: (0, 3, 38),
    40: (0, 3, 38),
    41: (0, 3, 38),
    42: (0, 3, 38),
    43: (0, 3, 38),
}


class GgufError(Exception):
    """The GGUF file is malformed, truncated or not a GGUF file."""


class GgufUnavailable(Exception):
    """The GGUF header cannot be read remotely (range requests unsupported, network error...)."""


def _ram_bytes() -> tuple[int | None, int | None]:
    """Return (total, available) RAM in bytes, or (None, None) when unknown."""
    if os.name == "nt":
        try:
            import ctypes

            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _MemStatus()
            status.dwLength = ctypes.sizeof(_MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys), int(status.ullAvailPhys)
        except Exception:  # noqa: BLE001 - information système facultative
            pass
    try:
        meminfo: dict[str, int] = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].endswith(":"):
                meminfo[parts[0][:-1]] = int(parts[1]) * 1024
        total = meminfo.get("MemTotal")
        available = meminfo.get("MemAvailable", meminfo.get("MemFree"))
        if total:
            return total, available
    except (OSError, ValueError):
        pass
    return None, None


def _disk_free_bytes() -> int | None:
    path = storage.MODELS_LOCAL_DIR
    while not path.exists() and path.parent != path:
        path = path.parent
    try:
        return shutil.disk_usage(path).free
    except OSError:
        return None


_GPU_CACHE: list[dict[str, Any]] | None = None


def _normalize_gpu_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower().replace("(tm)", "").replace("™", ""))


def _windows_registry_vram() -> dict[str, int]:
    """Dedicated VRAM per adapter name (64-bit, unlike WMI AdapterRAM) from the Windows registry."""
    result: dict[str, int] = {}
    base = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base) as key:
            index = 0
            while True:
                try:
                    sub = winreg.EnumKey(key, index)
                except OSError:
                    break
                index += 1
                if not sub[:4].isdigit():
                    continue
                try:
                    with winreg.OpenKey(key, sub) as adapter:
                        desc, _ = winreg.QueryValueEx(adapter, "DriverDesc")
                        size, _ = winreg.QueryValueEx(adapter, "HardwareInformation.qwMemorySize")
                except OSError:
                    continue
                if isinstance(size, bytes):
                    size = int.from_bytes(size[:8], "little")
                if isinstance(desc, str) and isinstance(size, int) and size > 0:
                    result[_normalize_gpu_name(desc)] = size
    except OSError:
        return {}
    return result


def _detect_windows_gpus() -> list[dict[str, Any]]:
    script = (
        "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
        "Get-CimInstance Win32_VideoController | "
        "Select-Object Name,AdapterRAM,DriverVersion | ConvertTo-Json -Compress"
    )
    try:
        completed = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            timeout=10,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        raw = completed.stdout.decode("utf-8", errors="replace").strip()
        data = json.loads(raw) if raw else []
    except (OSError, subprocess.SubprocessError, ValueError):
        data = []
    if isinstance(data, dict):
        data = [data]
    registry = _windows_registry_vram()
    gpus: list[dict[str, Any]] = []
    for item in data if isinstance(data, list) else []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("Name") or "").strip()
        if not name:
            continue
        try:
            adapter_ram = int(item.get("AdapterRAM") or 0)
        except (TypeError, ValueError):
            adapter_ram = 0
        vram = registry.get(_normalize_gpu_name(name), 0) or adapter_ram
        gpus.append({"name": name, "vram_bytes": vram or None, "driver": str(item.get("DriverVersion") or "")})
    return gpus


def _detect_nvidia_smi_gpus() -> list[dict[str, Any]]:
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True,
            timeout=5,
            check=False,
            text=True,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    gpus: list[dict[str, Any]] = []
    for line in completed.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 2 or not parts[0]:
            continue
        try:
            vram = int(float(parts[1]) * 1024 * 1024)
        except ValueError:
            vram = 0
        gpus.append({"name": parts[0], "vram_bytes": vram or None, "driver": parts[2] if len(parts) > 2 else ""})
    return gpus


def _probe_gpus() -> list[dict[str, Any]]:
    if os.name == "nt":
        return _detect_windows_gpus()
    if platform.system() == "Darwin":
        return []
    return _detect_nvidia_smi_gpus()


def detect_gpus() -> list[dict[str, Any]]:
    """Graphics adapters of this PC (name, memory), detected once and cached."""
    global _GPU_CACHE
    if _GPU_CACHE is None:
        _GPU_CACHE = _probe_gpus()
    return [dict(gpu) for gpu in _GPU_CACHE]


def llama_gpu_support() -> bool:
    """Whether the installed llama-cpp-python engine can offload layers to a GPU."""
    try:
        if importlib.util.find_spec("llama_cpp") is None:
            return False
        from llama_cpp import llama_cpp as backend

        return bool(backend.llama_supports_gpu_offload())
    except Exception:  # noqa: BLE001 - information facultative (moteur absent ou API différente)
        return False


def llama_cpp_version() -> str | None:
    """Version of the installed `llama-cpp-python` package, or None when absent."""
    if importlib.util.find_spec("llama_cpp") is None:
        return None
    try:
        return importlib.metadata.version("llama-cpp-python")
    except importlib.metadata.PackageNotFoundError:
        return "installé"


def _version_tuple(version: str | None) -> tuple[int, ...] | None:
    if not version:
        return None
    parts: list[int] = []
    for piece in version.split("."):
        digits = ""
        for ch in piece:
            if not ch.isdigit():
                break
            digits += ch
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts) if parts else None


def get_system_info() -> dict[str, Any]:
    ram_total, ram_available = _ram_bytes()
    version = llama_cpp_version()
    return {
        "ram_total_bytes": ram_total,
        "ram_available_bytes": ram_available,
        "disk_free_bytes": _disk_free_bytes(),
        "cpu": platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER") or "",
        "cpu_count": os.cpu_count(),
        "gpus": detect_gpus(),
        "gpu_offload_supported": llama_gpu_support(),
        "llama_cpp_version": version,
        "gguf_ready": version is not None,
    }


class _LocalReader:
    def __init__(self, path: Path) -> None:
        self._fh = path.open("rb")
        self.fetched = 0

    def close(self) -> None:
        self._fh.close()

    async def read(self, n: int) -> bytes:
        self.fetched += n
        if self.fetched > _GGUF_MAX_READ:
            raise GgufError("en-tête GGUF trop volumineux")
        data = self._fh.read(n)
        if len(data) != n:
            raise GgufError("fichier tronqué")
        return data

    async def skip(self, n: int) -> None:
        if n < 0:
            raise GgufError("décalage invalide")
        self._fh.seek(n, os.SEEK_CUR)


class _RemoteReader:
    """Buffered random-access reader using HTTP Range requests (never downloads the whole file)."""

    def __init__(self, client: httpx.AsyncClient, url: str) -> None:
        self._client = client
        self._url = url
        self._base = 0
        self._buf = b""
        self.pos = 0
        self.fetched = 0
        self.total: int | None = None

    async def _fill(self, n: int) -> None:
        if self._base <= self.pos and self.pos + n <= self._base + len(self._buf):
            return
        if self.fetched + n > _GGUF_MAX_READ:
            raise GgufError("en-tête GGUF trop volumineux")
        want = max(n, _REMOTE_CHUNK_SIZE)
        if self.total is not None:
            want = min(want, self.total - self.pos)
        if want <= 0:
            raise GgufError("fichier tronqué")
        headers = {"Range": f"bytes={self.pos}-{self.pos + want - 1}", "User-Agent": "BaubLLM/1.6"}
        try:
            resp = await self._client.get(self._url, headers=headers)
        except httpx.HTTPError as exc:
            raise GgufUnavailable(f"en-tête GGUF inaccessible ({exc.__class__.__name__})") from exc
        if resp.status_code != 206:
            raise GgufUnavailable(f"lecture partielle non disponible (HTTP {resp.status_code})")
        final = urlparse(str(resp.url))
        if final.scheme != "https" or _is_forbidden_ip_or_host((final.hostname or "").lower()):
            raise GgufUnavailable("redirection non sécurisée")
        total_txt = resp.headers.get("content-range", "").rsplit("/", 1)[-1]
        if total_txt.isdigit():
            self.total = int(total_txt)
        if not resp.content:
            raise GgufError("fichier tronqué")
        self._base = self.pos
        self._buf = resp.content
        self.fetched += len(resp.content)

    async def read(self, n: int) -> bytes:
        await self._fill(n)
        offset = self.pos - self._base
        data = self._buf[offset : offset + n]
        if len(data) != n:
            raise GgufError("fichier tronqué")
        self.pos += n
        return data

    async def skip(self, n: int) -> None:
        if n < 0:
            raise GgufError("décalage invalide")
        self.pos += n


async def _read_str(reader: Any, limit: int) -> str:
    size = struct.unpack("<Q", await reader.read(8))[0]
    if size > limit:
        raise GgufError("chaîne GGUF trop longue")
    return (await reader.read(size)).decode("utf-8", "replace")


async def _parse_gguf(reader: Any) -> dict[str, Any]:
    if await reader.read(4) != b"GGUF":
        raise GgufError("ce fichier n'est pas un GGUF valide")
    version = struct.unpack("<I", await reader.read(4))[0]
    if version not in (2, 3):
        raise GgufError(f"version GGUF {version} non gérée")
    n_tensors, n_kv = struct.unpack("<QQ", await reader.read(16))
    if n_kv > 10000 or n_tensors > 500000:
        raise GgufError("en-tête GGUF anormal")

    info: dict[str, Any] = {
        "version": version,
        "n_tensors": n_tensors,
        "architecture": None,
        "file_type": None,
        "split_count": None,
    }
    for _ in range(n_kv):
        key = await _read_str(reader, 1024 * 1024)
        vtype = struct.unpack("<I", await reader.read(4))[0]
        if vtype == 8:
            value: Any = await _read_str(reader, 4 * 1024 * 1024)
        elif vtype == 9:
            elem_type, count = struct.unpack("<IQ", await reader.read(12))
            if count > 5_000_000:
                raise GgufError("tableau GGUF anormal")
            if elem_type in _GGUF_SCALAR:
                await reader.skip(count * struct.calcsize(_GGUF_SCALAR[elem_type]))
            elif elem_type == 8:
                for _ in range(count):
                    size = struct.unpack("<Q", await reader.read(8))[0]
                    if size > 4 * 1024 * 1024:
                        raise GgufError("chaîne GGUF trop longue")
                    await reader.skip(size)
            else:
                raise GgufError(f"type de tableau GGUF inconnu ({elem_type})")
            value = None
        elif vtype in _GGUF_SCALAR:
            fmt = _GGUF_SCALAR[vtype]
            value = struct.unpack(fmt, await reader.read(struct.calcsize(fmt)))[0]
        else:
            raise GgufError(f"type de métadonnée GGUF inconnu ({vtype})")

        if key == "general.architecture" and isinstance(value, str):
            info["architecture"] = value
        elif key == "general.file_type" and isinstance(value, int):
            info["file_type"] = value
        elif key.endswith(".context_length") and isinstance(value, int) and value > 0:
            info["context_length"] = value
        elif key.endswith(".block_count") and isinstance(value, int) and value > 0:
            info["block_count"] = value
        elif key == "split.count" and isinstance(value, int) and value > 1:
            info["split_count"] = value

    types: set[int] = set()
    blocks: set[int] = set()
    for _ in range(n_tensors):
        name = await _read_str(reader, 1024 * 1024)
        match = re.match(r"blk\.(\d+)\.", name)
        if match:
            blocks.add(int(match.group(1)))
        n_dims = struct.unpack("<I", await reader.read(4))[0]
        if n_dims > 8:
            raise GgufError("tenseur GGUF anormal")
        await reader.skip(n_dims * 8)  # dimensions
        ttype = struct.unpack("<I", await reader.read(4))[0]
        await reader.skip(8)  # offset
        types.add(ttype)
    info["tensor_types"] = sorted(types)
    info["blocks_present"] = len(blocks)
    info["first_block"] = min(blocks) if blocks else None
    return info


async def inspect_gguf_file(path: Path) -> dict[str, Any]:
    reader = _LocalReader(path)
    try:
        info = await _parse_gguf(reader)
    finally:
        reader.close()
    info["size_bytes"] = path.stat().st_size
    return info


async def inspect_gguf_url(url: str, client: httpx.AsyncClient | None = None) -> dict[str, Any]:
    async def parse_with(active: httpx.AsyncClient) -> dict[str, Any]:
        reader = _RemoteReader(active, url)
        info = await _parse_gguf(reader)
        info["size_bytes"] = reader.total
        return info

    if client is not None:
        return await parse_with(client)
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(12.0, connect=5.0),
        follow_redirects=True,
        headers={"User-Agent": "BaubLLM/1.6"},
    ) as active:
        return await parse_with(active)


def _fmt_go(value: int | None) -> str:
    if value is None:
        return "?"
    return f"{value / 1024**3:.1f} Go".replace(".", ",")


def _gguf_summary(gguf: dict[str, Any] | None) -> str:
    if not gguf:
        return ""
    parts: list[str] = []
    if gguf.get("architecture"):
        parts.append(f"architecture {gguf['architecture']}")
    if gguf.get("block_count"):
        parts.append(f"{gguf['block_count']} couches")
    if gguf.get("context_length"):
        ctx = f"{int(gguf['context_length']):,}".replace(",", " ")
        parts.append(f"contexte {ctx} tokens")
    return "GGUF : " + " • ".join(parts) if parts else ""


def assess_compatibility(
    *,
    filename: str = "",
    size_bytes: int | None = None,
    gguf: dict[str, Any] | None = None,
    gguf_error: str | None = None,
    gguf_unavailable: str | None = None,
    system: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a compatibility report: level (ok/warn/bad/info) and detailed checks."""
    sysinfo = system if system is not None else get_system_info()
    checks: list[dict[str, str]] = []

    def add(level: str, text: str) -> None:
        checks.append({"level": level, "text": text})

    is_gguf = filename.lower().endswith(".gguf") or gguf is not None

    free = sysinfo.get("disk_free_bytes")
    if size_bytes and free is not None:
        if free < size_bytes:
            add("bad", f"Espace disque insuffisant : {_fmt_go(size_bytes)} à télécharger pour {_fmt_go(free)} libres.")
        elif free < size_bytes * 1.15:
            add("warn", f"Espace disque juste : {_fmt_go(size_bytes)} à télécharger pour {_fmt_go(free)} libres.")
        else:
            add("ok", f"Espace disque suffisant ({_fmt_go(free)} libres).")

    total = sysinfo.get("ram_total_bytes")
    available = sysinfo.get("ram_available_bytes")
    if size_bytes and total:
        ratio = size_bytes / total
        if ratio <= 0.6:
            add("ok", f"Taille du modèle ({_fmt_go(size_bytes)}) compatible avec les {_fmt_go(total)} de RAM.")
            if available is not None and size_bytes > available:
                add(
                    "info",
                    f"RAM disponible actuellement : {_fmt_go(available)} : fermez des applications avant de charger le modèle.",
                )
        elif ratio <= 0.85:
            add(
                "warn",
                f"Le modèle ({_fmt_go(size_bytes)}) occupera une grande partie des {_fmt_go(total)} de RAM : "
                "fermez les autres applications et réduisez la taille du contexte.",
            )
        else:
            add(
                "bad",
                f"Trop volumineux pour la RAM de ce PC ({_fmt_go(size_bytes)} pour {_fmt_go(total)}) : "
                "choisissez une quantification plus petite.",
            )

    gpus = sysinfo.get("gpus") or []
    if is_gguf and size_bytes and gpus:
        gpu = max(gpus, key=lambda item: int(item.get("vram_bytes") or 0))
        gpu_name = gpu.get("name") or "GPU"
        vram = int(gpu.get("vram_bytes") or 0)
        vram_label = f" ({_fmt_go(vram)})" if vram else ""
        if sysinfo.get("gpu_offload_supported"):
            if vram and size_bytes <= vram * 0.9:
                add(
                    "ok",
                    f"Taille du modèle ({_fmt_go(size_bytes)}) compatible avec la mémoire du GPU {gpu_name} "
                    f"({_fmt_go(vram)}) : exécution accélérée par le GPU possible.",
                )
            else:
                add(
                    "info",
                    f"Le modèle ({_fmt_go(size_bytes)}) dépasse la mémoire du GPU {gpu_name}{vram_label} : "
                    "il s'exécutera sur le processeur et la RAM (accélération partielle possible).",
                )
        else:
            add(
                "info",
                f"GPU détecté : {gpu_name}{vram_label}. Le moteur GGUF intégré (llama-cpp-python) est compilé "
                "sans accélération GPU : le modèle s'exécutera sur le processeur et la RAM.",
            )

    version = sysinfo.get("llama_cpp_version")
    version_key = _version_tuple(version)

    if is_gguf:
        if not version:
            add(
                "warn",
                "Moteur GGUF intégré absent (`llama-cpp-python` non installé) : utilisez Ollama, LM Studio "
                "ou un serveur `llama-server` pour ce modèle.",
            )
        if gguf_error:
            add("bad", f"Fichier GGUF illisible ou invalide ({gguf_error}).")
        elif gguf_unavailable:
            add("info", f"En-tête GGUF non analysé à distance ({gguf_unavailable}) : seule la taille est vérifiée.")
        elif gguf:
            split_count = gguf.get("split_count")
            block_total = gguf.get("block_count")
            blocks_present = gguf.get("blocks_present")
            if split_count:
                add("info", f"Modèle découpé en {split_count} fichiers : toutes les parties sont nécessaires pour le charger.")
            elif isinstance(block_total, int) and isinstance(blocks_present, int) and 0 < blocks_present < block_total:
                first_block = gguf.get("first_block")
                if first_block:
                    detail = f"seule la couche {first_block} est présente sur {block_total} annoncées"
                else:
                    detail = f"seulement {blocks_present} couches présentes sur {block_total} annoncées"
                add(
                    "bad",
                    f"Fichier incomplet ({detail}) : ce n'est pas un modèle complet. "
                    "C'est peut-être un module MTP/draft (ex. fichier `mtp-...gguf`), à utiliser avec le modèle principal, pas seul.",
                )
            arch = gguf.get("architecture")
            if arch:
                min_version = _MIN_LLAMA_CPP_FOR_ARCH.get(arch)
                if version and min_version:
                    if version_key is not None and version_key < min_version:
                        needed = ".".join(map(str, min_version))
                        add(
                            "bad",
                            f"Architecture `{arch}` non prise en charge par llama-cpp-python {version} : "
                            f"la version {needed} ou plus récente est requise (ou un serveur `llama-server` récent).",
                        )
                    else:
                        add("ok", f"Architecture `{arch}` prise en charge par llama-cpp-python {version}.")
                else:
                    add("info", f"Architecture `{arch}` (compatibilité non vérifiée automatiquement).")
            elif filename.lower().endswith(".gguf"):
                add("warn", "Architecture du modèle GGUF introuvable dans son en-tête.")
            tensor_types = [int(t) for t in gguf.get("tensor_types") or []]
            recent = sorted({t for t in tensor_types if t in _MIN_LLAMA_CPP_FOR_TYPE})
            unknown = sorted({t for t in tensor_types if t not in _GGUF_TYPE_NAMES and t not in _MIN_LLAMA_CPP_FOR_TYPE})
            if recent:
                names = ", ".join(f"{_GGUF_TYPE_NAMES[t]} ({t})" for t in recent)
                needed_key = max(_MIN_LLAMA_CPP_FOR_TYPE[t] for t in recent)
                needed = ".".join(map(str, needed_key))
                if version and version_key is not None and version_key < needed_key:
                    add(
                        "bad",
                        f"Type de quantification récent ({names}) non géré par llama-cpp-python {version} : "
                        f"version {needed} ou plus récente requise.",
                    )
                elif version:
                    add("ok", f"Quantification ({names}) prise en charge par llama-cpp-python {version}.")
            if unknown:
                listed = ", ".join(map(str, unknown))
                add(
                    "warn",
                    f"Type(s) de tenseurs inconnus ({listed}) : le modèle est peut-être plus récent que prévu, "
                    "un moteur à jour sera peut-être nécessaire.",
                )

    levels = {c["level"] for c in checks}
    if "bad" in levels:
        level = "bad"
    elif "warn" in levels:
        level = "warn"
    elif "ok" in levels:
        level = "ok"
    else:
        level = "info"
    return {"level": level, "checks": checks}


def assess_gguf(
    *,
    filename: str = "",
    size_bytes: int | None = None,
    gguf: dict[str, Any] | None = None,
    gguf_error: str | None = None,
    gguf_unavailable: str | None = None,
    system: dict[str, Any] | None = None,
) -> dict[str, Any]:
    result = assess_compatibility(
        filename=filename,
        size_bytes=size_bytes,
        gguf=gguf,
        gguf_error=gguf_error,
        gguf_unavailable=gguf_unavailable,
        system=system,
    )
    result["model"] = {
        "filename": filename,
        "size_bytes": size_bytes if size_bytes is not None else (gguf or {}).get("size_bytes"),
        "gguf": gguf,
        "summary": _gguf_summary(gguf),
    }
    result["system"] = system if system is not None else get_system_info()
    return result


async def check_url_compat(raw_url: str, filename: str | None = None, size_bytes: int | None = None) -> dict[str, Any]:
    """Full check of a remote model file URL (GGUF header via range requests + PC resources)."""
    direct_url, _source = normalize_direct_download_url(raw_url)
    name = filename or Path(urlparse(direct_url).path).name
    system = get_system_info()
    gguf: dict[str, Any] | None = None
    gguf_error: str | None = None
    gguf_unavailable: str | None = None
    if name.lower().endswith(".gguf"):
        try:
            gguf = await inspect_gguf_url(direct_url)
            if size_bytes is None:
                size_bytes = gguf.get("size_bytes")
        except GgufError as exc:
            gguf_error = str(exc)
        except GgufUnavailable as exc:
            gguf_unavailable = str(exc)
    return assess_gguf(
        filename=name,
        size_bytes=size_bytes,
        gguf=gguf,
        gguf_error=gguf_error,
        gguf_unavailable=gguf_unavailable,
        system=system,
    )


async def check_gguf_path(path: Path, filename: str | None = None) -> dict[str, Any]:
    """Full check of a GGUF file on disk, wherever it is located."""
    name = filename or path.name
    system = get_system_info()
    try:
        size_bytes: int | None = path.stat().st_size
    except OSError:
        size_bytes = None
    gguf: dict[str, Any] | None = None
    gguf_error: str | None = None
    if name.lower().endswith(".gguf"):
        try:
            gguf = await inspect_gguf_file(path)
            if size_bytes is None:
                size_bytes = gguf.get("size_bytes")
        except (GgufError, OSError) as exc:
            gguf_error = str(exc) or exc.__class__.__name__
    return assess_gguf(filename=name, size_bytes=size_bytes, gguf=gguf, gguf_error=gguf_error, system=system)


_GGUF_HEADER_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}
_GGUF_HEADER_LOCK = threading.Lock()


def _inspect_gguf_header_cached(path: Path) -> dict[str, Any]:
    stat = path.stat()
    key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    with _GGUF_HEADER_LOCK:
        cached = _GGUF_HEADER_CACHE.get(key)
    if cached is not None:
        return cached
    info = asyncio.run(inspect_gguf_file(path))
    with _GGUF_HEADER_LOCK:
        if len(_GGUF_HEADER_CACHE) >= 32:
            _GGUF_HEADER_CACHE.clear()
        _GGUF_HEADER_CACHE[key] = info
    return info


def check_local_file_sync(
    path: Path, filename: str | None = None, system: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Full check of a local GGUF file for sync routes (header cached by path, mtime and size)."""
    name = filename or path.name
    system = system if system is not None else get_system_info()
    try:
        size_bytes: int | None = path.stat().st_size
    except OSError:
        size_bytes = None
    gguf: dict[str, Any] | None = None
    gguf_error: str | None = None
    if name.lower().endswith(".gguf"):
        try:
            gguf = _inspect_gguf_header_cached(path)
        except (GgufError, OSError) as exc:
            gguf_error = str(exc) or exc.__class__.__name__
    return assess_gguf(filename=name, size_bytes=size_bytes, gguf=gguf, gguf_error=gguf_error, system=system)


async def check_local_file_compat(filename: str) -> dict[str, Any]:
    """Full check of a model file already present in models_locaux/."""
    safe = sanitize_filename(filename)
    root = storage.MODELS_LOCAL_DIR.resolve()
    path = (root / safe).resolve()
    if path.parent != root or not path.is_file():
        raise DownloadError("Fichier introuvable dans models_locaux/.")
    return await check_gguf_path(path, filename=safe)
