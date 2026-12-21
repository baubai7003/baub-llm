"""Direct AI model discovery and background downloader for Hugging Face and GitHub."""

from __future__ import annotations

import asyncio
import ipaddress
import os
import re
import socket
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote, urlparse

import httpx

import storage

ALLOWED_INITIAL_HOSTS = {
    "huggingface.co",
    "www.huggingface.co",
    "hf.co",
    "github.com",
    "www.github.com",
    "raw.githubusercontent.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
}

MODEL_FILE_EXTENSIONS = (".gguf", ".safetensors", ".bin", ".onnx", ".pt", ".pth", ".zip", ".tar.gz")
CHUNK_SIZE = 256 * 1024


class DownloadError(Exception):
    """Raised when a model URL or download operation is invalid."""


def _is_forbidden_ip_or_host(hostname: str) -> bool:
    if not hostname:
        return True
    lower = hostname.lower().strip(".")
    if lower in ("localhost", "localhost.localdomain") or lower.endswith(".local"):
        return True
    try:
        infos = socket.getaddrinfo(hostname, None)
    except OSError:
        return False
    for info in infos:
        ip_str = info[4][0].split("%")[0]
        try:
            ip = ipaddress.ip_address(ip_str)
        except ValueError:
            continue
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved:
            return True
    return False


def _validate_external_https_url(url: str, require_allowed_host: bool = True) -> str:
    clean = url.strip()
    parsed = urlparse(clean)
    if parsed.scheme != "https" or not parsed.netloc:
        raise DownloadError("Seules les URL HTTPS valides sont autorisées.")
    host = (parsed.hostname or "").lower()
    if require_allowed_host and host not in ALLOWED_INITIAL_HOSTS:
        raise DownloadError(
            "Source non autorisée. Utilisez uniquement une URL Hugging Face (huggingface.co / hf.co) ou GitHub (github.com)."
        )
    if _is_forbidden_ip_or_host(host):
        raise DownloadError("Accès refusé aux adresses locales ou privées.")
    return clean


def sanitize_filename(raw_name: str) -> str:
    base = Path(unquote(raw_name.split("?")[0].split("#")[0])).name.strip()
    safe = re.sub(r"[^a-zA-Z0-9._-]", "_", base)
    if not safe or safe in (".", "..") or safe.startswith("."):
        raise DownloadError("Nom de fichier invalide.")
    return safe


def normalize_direct_download_url(raw_url: str) -> tuple[str, str]:
    """Normalize a Hugging Face or GitHub file URL into a direct download URL + source label."""
    url = _validate_external_https_url(raw_url, require_allowed_host=True)
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    path = parsed.path

    if host in ("huggingface.co", "www.huggingface.co", "hf.co"):
        # Convert /blob/<rev>/<path> -> /resolve/<rev>/<path>
        m_blob = re.match(r"^/([^/]+/[^/]+)/blob/([^/]+)/(.+)$", path)
        if m_blob:
            repo, rev, fpath = m_blob.groups()
            return f"https://huggingface.co/{repo}/resolve/{rev}/{fpath}", "huggingface"
        return url, "huggingface"

    if host in ("github.com", "www.github.com"):
        m_blob = re.match(r"^/([^/]+/[^/]+)/blob/([^/]+)/(.+)$", path)
        if m_blob:
            repo, rev, fpath = m_blob.groups()
            return f"https://raw.githubusercontent.com/{repo}/{rev}/{fpath}", "github"
        return url, "github"

    return url, "github"


async def search_huggingface_models(query: str, limit: int = 10) -> list[dict[str, Any]]:
    """Search Hugging Face Hub for GGUF repositories."""
    q = query.strip()
    if not q:
        return []
    api_url = (
        f"https://huggingface.co/api/models?search={quote(q)}"
        f"&filter=gguf&sort=downloads&direction=-1&limit={min(max(limit, 1), 20)}"
    )
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(api_url, headers={"User-Agent": "BaubLLM/1.1"})
    if resp.status_code >= 400:
        raise DownloadError(f"Erreur API Hugging Face ({resp.status_code}).")
    data = resp.json()
    if not isinstance(data, list):
        return []

    results: list[dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        model_id = item.get("id")
        if not model_id:
            continue
        results.append(
            {
                "id": model_id,
                "url": f"https://huggingface.co/{model_id}",
                "downloads": item.get("downloads", 0),
                "likes": item.get("likes", 0),
                "source": "huggingface",
            }
        )
    return results


async def inspect_model_source(raw_input: str) -> dict[str, Any]:
    """Inspect a Hugging Face or GitHub repo/release/file URL and list downloadable model files."""
    text = raw_input.strip()
    if not text:
        raise DownloadError("Veuillez saisir une URL Hugging Face/GitHub ou un identifiant `auteur/depot`.")

    # Allow shorthand like "bartowski/Llama-3.2-1B-Instruct-GGUF" -> Hugging Face repo
    if "://" not in text and re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", text):
        text = f"https://huggingface.co/{text}"

    url = _validate_external_https_url(text, require_allowed_host=True)
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    path = parsed.path.rstrip("/")

    if host in ("huggingface.co", "www.huggingface.co", "hf.co"):
        # Direct file URL (/resolve/ or /blob/)
        if re.match(r"^/([^/]+/[^/]+)/(resolve|blob)/([^/]+)/(.+)$", path):
            direct_url, source = normalize_direct_download_url(url)
            fname = sanitize_filename(direct_url)
            return {
                "source": source,
                "repo": "/".join(path.strip("/").split("/")[:2]),
                "files": [{"name": fname, "size_bytes": None, "download_url": direct_url, "source": source}],
            }

        # Repo URL: https://huggingface.co/<owner>/<repo>
        m_repo = re.match(r"^/([^/]+/[^/]+)(?:/tree/([^/]+))?$", path)
        if not m_repo:
            raise DownloadError("Format d'URL Hugging Face non reconnu. Utilisez https://huggingface.co/auteur/modele")
        repo_id = m_repo.group(1)
        rev = m_repo.group(2) or "main"

        api_url = f"https://huggingface.co/api/models/{repo_id}?blobs=true"
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(api_url, headers={"User-Agent": "BaubLLM/1.1"})
        if resp.status_code == 404:
            raise DownloadError(f"Dépôt Hugging Face introuvable : {repo_id}")
        if resp.status_code >= 400:
            raise DownloadError(f"Erreur API Hugging Face ({resp.status_code}).")

        info = resp.json()
        siblings = info.get("siblings") or []
        files: list[dict[str, Any]] = []
        for s in siblings:
            if not isinstance(s, dict):
                continue
            rfilename = str(s.get("rfilename") or "")
            if not rfilename.lower().endswith(MODEL_FILE_EXTENSIONS):
                continue
            size = s.get("size")
            if size is None and isinstance(s.get("lfs"), dict):
                size = s["lfs"].get("size")
            files.append(
                {
                    "name": Path(rfilename).name,
                    "path": rfilename,
                    "size_bytes": size,
                    "download_url": f"https://huggingface.co/{repo_id}/resolve/{rev}/{rfilename}",
                    "source": "huggingface",
                }
            )
        # Prioritize .gguf files first
        files.sort(key=lambda f: (0 if f["name"].lower().endswith(".gguf") else 1, f["name"].lower()))
        return {"source": "huggingface", "repo": repo_id, "files": files}

    if host in ("github.com", "www.github.com"):
        # Direct release asset or blob file
        if "/releases/download/" in path or "/blob/" in path:
            direct_url, source = normalize_direct_download_url(url)
            fname = sanitize_filename(direct_url)
            return {
                "source": source,
                "repo": "/".join(path.strip("/").split("/")[:2]),
                "files": [{"name": fname, "size_bytes": None, "download_url": direct_url, "source": source}],
            }

        m_repo = re.match(r"^/([^/]+/[^/]+)(?:/releases(?:/tag/([^/]+))?)?$", path)
        if not m_repo:
            raise DownloadError("Format d'URL GitHub non reconnu. Utilisez https://github.com/auteur/depot")
        repo_id = m_repo.group(1)
        tag = m_repo.group(2)

        api_url = (
            f"https://api.github.com/repos/{repo_id}/releases/tags/{tag}"
            if tag
            else f"https://api.github.com/repos/{repo_id}/releases?per_page=5"
        )
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(
                api_url,
                headers={"User-Agent": "BaubLLM/1.1", "Accept": "application/vnd.github+json"},
            )
        if resp.status_code == 404:
            raise DownloadError(f"Dépôt ou release GitHub introuvable : {repo_id}")
        if resp.status_code >= 400:
            raise DownloadError(f"Erreur API GitHub ({resp.status_code}).")

        raw = resp.json()
        releases = [raw] if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
        files = []
        for rel in releases:
            if not isinstance(rel, dict):
                continue
            tag_name = rel.get("tag_name") or ""
            for asset in rel.get("assets") or []:
                if not isinstance(asset, dict):
                    continue
                name = str(asset.get("name") or "")
                dl = str(asset.get("browser_download_url") or "")
                if not name or not dl:
                    continue
                files.append(
                    {
                        "name": name,
                        "tag": tag_name,
                        "size_bytes": asset.get("size"),
                        "download_url": dl,
                        "source": "github",
                    }
                )
        files.sort(key=lambda f: (0 if f["name"].lower().endswith(".gguf") else 1, f["name"].lower()))
        return {"source": "github", "repo": repo_id, "files": files}

    # raw.githubusercontent.com / objects.githubusercontent.com etc.
    direct_url, source = normalize_direct_download_url(url)
    fname = sanitize_filename(direct_url)
    return {
        "source": source,
        "repo": host,
        "files": [{"name": fname, "size_bytes": None, "download_url": direct_url, "source": source}],
    }


def list_local_model_files() -> list[dict[str, Any]]:
    """List downloaded model files inside models_locaux/."""
    root = storage.MODELS_LOCAL_DIR
    root.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    for p in sorted(root.iterdir()):
        if not p.is_file() or p.name.startswith(".") or p.suffix == ".part":
            continue
        stat = p.stat()
        items.append(
            {
                "filename": p.name,
                "size_bytes": stat.st_size,
                "modified_at": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
                "is_gguf": p.suffix.lower() == ".gguf",
            }
        )
    return items


def delete_local_model_file(filename: str) -> bool:
    """Safely delete a model file from models_locaux/."""
    safe = sanitize_filename(filename)
    root = storage.MODELS_LOCAL_DIR.resolve()
    target = (root / safe).resolve()
    if target.parent != root:
        raise DownloadError("Accès refusé : chemin invalide.")
    if not target.exists() or not target.is_file():
        return False
    try:
        target.unlink()
    except PermissionError as exc:
        raise DownloadError(
            "Impossible de supprimer le fichier : il est utilisé par un modèle chargé en mémoire ou un autre programme."
        ) from exc
    except OSError as exc:
        raise DownloadError(f"Impossible de supprimer le fichier : {exc}") from exc
    return True


def _register_downloaded_model(filename: str, source: str, url: str) -> dict[str, Any] | None:
    if not filename.lower().endswith(".gguf"):
        return None
    models = storage.get_models()
    if any(m.get("model_name") == filename or Path(str(m.get("model_name", ""))).name == filename for m in models):
        return None
    entry = {
        "id": f"local_gguf-{str(uuid.uuid4())[:6]}",
        "name": Path(filename).stem,
        "provider": "local_gguf",
        "location": "local",
        "base_url": "",
        "model_name": filename,
        "api_key": "",
        "description": f"Téléchargé depuis {source} ({url})",
    }
    models.append(entry)
    storage.save_models(models)
    return entry


class ModelDownloadManager:
    """Manages background model downloads with progress tracking and cancellation."""

    def __init__(self) -> None:
        self.jobs: dict[str, dict[str, Any]] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}

    def list_jobs(self) -> list[dict[str, Any]]:
        return list(reversed(list(self.jobs.values())))

    def start_download(
        self,
        raw_url: str,
        filename: str | None = None,
        auto_register: bool = True,
        client_factory: Any = None,
    ) -> dict[str, Any]:
        direct_url, source = normalize_direct_download_url(raw_url)
        safe_name = sanitize_filename(filename) if filename and filename.strip() else sanitize_filename(direct_url)

        storage.MODELS_LOCAL_DIR.mkdir(parents=True, exist_ok=True)
        job_id = str(uuid.uuid4())[:8]
        job = {
            "id": job_id,
            "url": direct_url,
            "filename": safe_name,
            "source": source,
            "status": "queued",
            "downloaded_bytes": 0,
            "total_bytes": None,
            "progress": 0,
            "error": None,
            "auto_register": auto_register,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        self.jobs[job_id] = job
        task = asyncio.create_task(self._run_download(job_id, client_factory=client_factory))
        self._tasks[job_id] = task
        return dict(job)

    def cancel_download(self, job_id: str) -> dict[str, Any] | None:
        job = self.jobs.get(job_id)
        if not job:
            return None
        task = self._tasks.get(job_id)
        if task and not task.done():
            job["status"] = "cancelled"
            task.cancel()
        return dict(job)

    async def _run_download(self, job_id: str, client_factory: Any = None) -> None:
        job = self.jobs[job_id]
        part_path = storage.MODELS_LOCAL_DIR / f".{job['filename']}.{job_id}.part"
        final_path = storage.MODELS_LOCAL_DIR / job["filename"]

        try:
            job["status"] = "downloading"
            factory = client_factory or (
                lambda: httpx.AsyncClient(
                    timeout=httpx.Timeout(connect=20.0, read=60.0, write=30.0, pool=10.0),
                    follow_redirects=True,
                )
            )
            async with factory() as client, client.stream(
                "GET",
                job["url"],
                headers={"User-Agent": "BaubLLM/1.1"},
            ) as resp:
                if resp.status_code >= 400:
                    raise DownloadError(f"Erreur HTTP {resp.status_code} lors du téléchargement.")

                final_host = (urlparse(str(resp.url)).hostname or "").lower()
                if urlparse(str(resp.url)).scheme != "https" or _is_forbidden_ip_or_host(final_host):
                    raise DownloadError("Redirection bloquée vers une URL non sécurisée.")

                content_len = resp.headers.get("content-length")
                if content_len and content_len.isdigit():
                    job["total_bytes"] = int(content_len)

                downloaded = 0
                with part_path.open("wb") as out_file:
                    async for chunk in resp.aiter_bytes(chunk_size=CHUNK_SIZE):
                        if not chunk:
                            continue
                        out_file.write(chunk)
                        downloaded += len(chunk)
                        job["downloaded_bytes"] = downloaded
                        if job["total_bytes"]:
                            job["progress"] = min(99, int(downloaded * 100 / job["total_bytes"]))

            os.replace(part_path, final_path)
            job["status"] = "completed"
            job["progress"] = 100
            if job["auto_register"]:
                _register_downloaded_model(job["filename"], job["source"], job["url"])
        except asyncio.CancelledError:
            job["status"] = "cancelled"
            job["error"] = "Téléchargement annulé."
            part_path.unlink(missing_ok=True)
        except Exception as exc:
            job["status"] = "error"
            job["error"] = str(exc)
            part_path.unlink(missing_ok=True)
        finally:
            self._tasks.pop(job_id, None)


download_manager = ModelDownloadManager()
