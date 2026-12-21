"""Text extraction from documents (txt/md/code, html, docx, pdf), shared by the RAG plugin and chat attachments."""

from __future__ import annotations

import html
import io
import re
import zipfile
from pathlib import Path

TEXT_EXTS = {
    ".txt", ".md", ".markdown", ".rst", ".csv", ".tsv", ".json", ".log", ".ini", ".cfg", ".yaml", ".yml",
    ".toml", ".xml", ".py", ".js", ".ts", ".java", ".c", ".cpp", ".h", ".cs", ".sql", ".sh", ".bat", ".ps1",
    ".kt", ".go", ".rs", ".php", ".rb", ".css",
}
HTML_EXTS = {".html", ".htm"}
SUPPORTED_EXTS = TEXT_EXTS | HTML_EXTS | {".docx", ".pdf"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"}

MAX_PDF_PAGES = 600


class DocReadError(Exception):
    """A document that cannot be read (the message explains why, in French)."""


def decode_bytes(raw: bytes) -> str:
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def strip_html(text: str) -> str:
    text = re.sub(r"(?is)<(script|style|noscript|svg).*?</\1>", " ", text)
    text = re.sub(r"(?i)</(p|div|li|h[1-6]|tr|br)\s*>|<br\s*/?>", "\n\n", text)
    text = re.sub(r"<[^>]+>", " ", text)
    return html.unescape(text)


def read_docx(raw: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            xml = z.read("word/document.xml").decode("utf-8", errors="replace")
    except (zipfile.BadZipFile, KeyError) as exc:
        raise DocReadError("fichier Word illisible") from exc
    xml = re.sub(r"</w:p>", "\n\n", xml)
    xml = re.sub(r"<w:(tab|br)\s*/>", " ", xml)
    return html.unescape(re.sub(r"<[^>]+>", "", xml))


def read_pdf(raw: bytes) -> list[tuple[int | None, str]]:
    try:
        from pypdf import PdfReader  # type: ignore
    except ImportError as exc:
        raise DocReadError("lecture PDF indisponible (installez pypdf : pip install pypdf)") from exc
    try:
        reader = PdfReader(io.BytesIO(raw))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as exc:
                raise DocReadError("PDF protégé par mot de passe") from exc
        pages: list[tuple[int | None, str]] = []
        for number, page in enumerate(reader.pages[:MAX_PDF_PAGES], start=1):
            try:
                text = page.extract_text() or ""
            except Exception:
                text = ""
            if text.strip():
                pages.append((number, text))
    except DocReadError:
        raise
    except Exception as exc:
        raise DocReadError(f"PDF illisible ({exc})") from exc
    if not pages:
        raise DocReadError("PDF sans texte (document scanné ?)")
    return pages


def extract_bytes(raw: bytes, ext: str) -> list[tuple[int | None, str]]:
    """Return [(page or None, text)] for a document given its bytes and extension."""
    ext = ext.lower()
    if ext in IMAGE_EXTS:
        raise DocReadError("les images ne sont pas prises en charge (le modèle ne lit que du texte)")
    if ext not in SUPPORTED_EXTS:
        raise DocReadError(f"format « {ext or 'sans extension'} » non pris en charge")
    if ext == ".pdf":
        return read_pdf(raw)
    if ext == ".docx":
        return [(None, read_docx(raw))]
    if b"\x00" in raw[:2000]:
        raise DocReadError("fichier binaire")
    text = decode_bytes(raw)
    if ext in HTML_EXTS:
        text = strip_html(text)
    return [(None, text)]


def extract(path: Path) -> list[tuple[int | None, str]]:
    return extract_bytes(path.read_bytes(), path.suffix)
