"""Windows DPAPI encryption for secrets stored in JSON files (API keys).

A value protected on this machine by the current Windows user cannot be read by
another account, nor after copying the JSON file to another computer. On other
systems (or if DPAPI is unavailable) values are stored as-is.
"""

from __future__ import annotations

import base64
import binascii
import ctypes
import logging
import os
from typing import Any

log = logging.getLogger("baub.secrets")

DPAPI_PREFIX = "dpapi:"
_CRYPTPROTECT_UI_FORBIDDEN = 0x1


class _DataBlob(ctypes.Structure):
    _fields_ = [("cbData", ctypes.c_uint32), ("pbData", ctypes.POINTER(ctypes.c_char))]


def _dpapi(protect: bool, data: bytes) -> bytes | None:
    if os.name != "nt":
        return None
    try:
        crypt32 = ctypes.windll.crypt32
        kernel32 = ctypes.windll.kernel32
        kernel32.LocalFree.argtypes = [ctypes.c_void_p]
        kernel32.LocalFree.restype = ctypes.c_void_p

        buf = ctypes.create_string_buffer(data, len(data))
        blob_in = _DataBlob(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
        blob_out = _DataBlob()

        if protect:
            crypt32.CryptProtectData.argtypes = [
                ctypes.POINTER(_DataBlob),
                ctypes.c_wchar_p,
                ctypes.POINTER(_DataBlob),
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.POINTER(_DataBlob),
            ]
            crypt32.CryptProtectData.restype = ctypes.c_int
            ok = crypt32.CryptProtectData(
                ctypes.byref(blob_in), "Baub LLM", None, None, None, _CRYPTPROTECT_UI_FORBIDDEN, ctypes.byref(blob_out)
            )
        else:
            crypt32.CryptUnprotectData.argtypes = [
                ctypes.POINTER(_DataBlob),
                ctypes.c_void_p,
                ctypes.POINTER(_DataBlob),
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.POINTER(_DataBlob),
            ]
            crypt32.CryptUnprotectData.restype = ctypes.c_int
            ok = crypt32.CryptUnprotectData(
                ctypes.byref(blob_in), None, None, None, None, _CRYPTPROTECT_UI_FORBIDDEN, ctypes.byref(blob_out)
            )
        if not ok:
            return None
        try:
            return ctypes.string_at(blob_out.pbData, blob_out.cbData)
        finally:
            kernel32.LocalFree(blob_out.pbData)
    except Exception:  # noqa: BLE001 - DPAPI failure must never break saving settings
        log.exception("Erreur DPAPI")
        return None


def protect(value: str) -> str:
    """Encrypt a secret for storage with Windows DPAPI (plain value when unavailable)."""
    clean = value or ""
    if not clean.strip() or clean.startswith(DPAPI_PREFIX):
        return clean
    blob = _dpapi(True, clean.encode("utf-8"))
    if blob is None:
        if os.name == "nt":
            log.warning("Chiffrement DPAPI indisponible : le secret est enregistré en clair.")
        return clean
    return DPAPI_PREFIX + base64.b64encode(blob).decode("ascii")


def unprotect(value: str) -> str:
    """Decrypt a stored secret; plain (legacy) values are returned unchanged.

    An undecryptable value (another Windows account or PC, corrupted data) becomes empty.
    """
    token = value or ""
    if not token.startswith(DPAPI_PREFIX):
        return token
    try:
        raw = base64.b64decode(token[len(DPAPI_PREFIX) :], validate=True)
    except (binascii.Error, ValueError):
        log.warning("Secret chiffré corrompu : il sera ignoré.")
        return ""
    blob: Any = _dpapi(False, raw)
    if blob is None:
        log.warning("Secret chiffré illisible (autre compte Windows ou autre machine ?) : il sera ignoré.")
        return ""
    try:
        return blob.decode("utf-8")
    except UnicodeDecodeError:
        log.warning("Secret chiffré corrompu : il sera ignoré.")
        return ""
