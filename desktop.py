"""Lance Baub LLM dans une fenêtre dédiée (logiciel) au lieu du navigateur.

Démarre le serveur local en arrière-plan, puis affiche l'interface dans une
fenêtre native (pywebview / Edge WebView2). Fermer la fenêtre arrête le serveur.
À lancer avec pythonw.exe pour ne voir aucune fenêtre de console.
"""

from __future__ import annotations

import contextlib
import os
import socket
import sys
import threading
import time
import traceback
import webbrowser

# Avec pythonw.exe, stdout/stderr n'existent pas : on les redirige pour éviter tout plantage.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115 - redirection pour toute la durée du processus
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115

import uvicorn  # noqa: E402

import storage  # noqa: E402

HOST = "127.0.0.1"
WINDOW_TITLE = "Baub LLM"


def _find_free_port(start: int = 8000) -> int:
    for port in range(start, start + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex((HOST, port)) != 0:
                return port
    raise RuntimeError("Aucun port libre trouvé entre 8000 et 8049.")


def _wait_until_ready(port: int, timeout: float = 30.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            if s.connect_ex((HOST, port)) == 0:
                return True
        time.sleep(0.2)
    return False


def _icon_path():
    for base in (storage.BUNDLE_DIR, storage.BASE_DIR):
        candidate = base / "icon.ico"
        if candidate.exists():
            return candidate
    return None


def _apply_window_icon(title: str, icon_path) -> None:
    """Windows : applique l'icône à la fenêtre et à la barre des tâches."""
    if sys.platform != "win32" or icon_path is None:
        return
    try:
        import ctypes

        user32 = ctypes.windll.user32
        hwnd = 0
        for _ in range(100):
            hwnd = user32.FindWindowW(None, title)
            if hwnd:
                break
            time.sleep(0.1)
        if not hwnd:
            return
        image_icon, lr_loadfromfile, wm_seticon = 1, 0x10, 0x80
        for kind, size in ((0, 16), (1, 48)):  # ICON_SMALL, ICON_BIG
            hicon = user32.LoadImageW(None, str(icon_path), image_icon, size, size, lr_loadfromfile)
            if hicon:
                user32.SendMessageW(hwnd, wm_seticon, kind, hicon)
    except Exception:
        pass  # l'icône est un détail esthétique : ne jamais bloquer le démarrage


def _log_crash() -> None:
    try:
        storage.DATA_DIR.mkdir(parents=True, exist_ok=True)
        (storage.DATA_DIR / "desktop_error.log").write_text(traceback.format_exc(), encoding="utf-8")
    except OSError:
        pass


def main() -> None:
    storage.ensure_dirs()
    if sys.platform == "win32":
        try:  # identité propre dans la barre des tâches (au lieu de celle de Python)
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("BaubLLM.Desktop")
        except Exception:
            pass
    import app as baub_app  # import tardif : charge toute l'application

    port = _find_free_port()
    url = f"http://{HOST}:{port}"
    config = uvicorn.Config(baub_app.app, host=HOST, port=port, log_config=None, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name="baub-server", daemon=True)
    thread.start()

    if not _wait_until_ready(port):
        raise RuntimeError("Le serveur local n'a pas démarré (voir data/baub.log).")

    try:
        import webview  # pywebview
    except ImportError:
        # Repli : navigateur, si pywebview n'est pas installé
        webbrowser.open(url)
        thread.join()
        return

    with contextlib.suppress(Exception):
        webview.settings["ALLOW_DOWNLOADS"] = True  # permet le bouton « Exporter »

    webview.create_window(WINDOW_TITLE, url, width=1280, height=820, min_size=(900, 600))
    webview.start(_apply_window_icon, (WINDOW_TITLE, _icon_path()))  # bloque jusqu'à la fermeture

    server.should_exit = True
    thread.join(timeout=5)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        _log_crash()
        raise
