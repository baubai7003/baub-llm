"""Dynamic plugin loader for local Python plugins in ./plugins.

Sécurité : seuls les plugins ACTIVÉS sont exécutés (import). Les plugins
désactivés sont simplement analysés statiquement (module ``ast``) pour
afficher leurs informations dans l'interface, sans exécuter leur code.
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import importlib.util
import inspect
import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import storage

log = logging.getLogger("baub.plugins")

TOOL_TIMEOUT_SECONDS = 30.0
MAX_TOOL_RESULT_CHARS = 8000
VALID_PLUGIN_PERMISSIONS = ("ask", "allow", "block")


def configured_plugin_permissions(cfg: dict[str, Any] | None = None) -> dict[str, str]:
    """Explicit per-plugin permissions stored in the config (invalid entries ignored)."""
    cfg = cfg if cfg is not None else storage.get_config()
    raw = cfg.get("plugin_permissions")
    if not isinstance(raw, dict):
        return {}
    return {
        str(plugin_id): str(level)
        for plugin_id, level in raw.items()
        if isinstance(plugin_id, str) and plugin_id and level in VALID_PLUGIN_PERMISSIONS
    }


def effective_plugin_permission(plugin_id: str, cfg: dict[str, Any] | None = None) -> str:
    """Permission applied to a plugin: explicit value, else the global confirmation setting."""
    cfg = cfg if cfg is not None else storage.get_config()
    explicit = configured_plugin_permissions(cfg).get(plugin_id)
    if explicit:
        return explicit
    return "ask" if cfg.get("confirm_dangerous_tools", True) else "allow"


def configured_tool_permissions(cfg: dict[str, Any] | None = None) -> dict[str, str]:
    """Explicit per-tool permissions stored in the config (invalid entries ignored)."""
    cfg = cfg if cfg is not None else storage.get_config()
    raw = cfg.get("tool_permissions")
    if not isinstance(raw, dict):
        return {}
    return {
        str(tool_name): str(level)
        for tool_name, level in raw.items()
        if isinstance(tool_name, str) and tool_name and level in VALID_PLUGIN_PERMISSIONS
    }


def effective_tool_permission(
    tool_name: str, plugin_id: str, cfg: dict[str, Any] | None = None
) -> str:
    """Permission applied to a tool: per-tool, else per-plugin, else global setting."""
    cfg = cfg if cfg is not None else storage.get_config()
    explicit_tool = configured_tool_permissions(cfg).get(tool_name)
    if explicit_tool:
        return explicit_tool
    return effective_plugin_permission(plugin_id, cfg)

_JSON_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
}


def _matches_type(value: Any, expected: str) -> bool:
    if expected in ("integer", "number") and isinstance(value, bool):
        return False
    return isinstance(value, _JSON_TYPES[expected])


def _not_loaded(_arguments: dict[str, Any]) -> str:
    raise RuntimeError("Ce plugin est désactivé.")


@dataclass
class LoadedTool:
    plugin_id: str
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any]], Any]
    dangerous: bool = False  # outil sensible : confirmation demandée avant exécution
    snapshot: Callable[[dict[str, Any]], Any] | None = None
    undo: Callable[[Any], Any] | None = None

    @property
    def undoable(self) -> bool:
        return callable(self.snapshot) and callable(self.undo)


@dataclass
class LoadedPlugin:
    id: str
    name: str
    description: str
    version: str
    file_path: str
    enabled: bool = True
    error: str | None = None
    tools: list[LoadedTool] = field(default_factory=list)


def _inspect_source(py_file: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read PLUGIN_INFO and tool metadata WITHOUT executing the plugin."""
    tree = ast.parse(py_file.read_text(encoding="utf-8"))
    info: dict[str, Any] = {}
    tools: list[dict[str, Any]] = []

    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if not isinstance(target, ast.Name):
                continue
            if target.id == "PLUGIN_INFO":
                try:
                    value = ast.literal_eval(node.value)
                except (ValueError, SyntaxError):
                    continue
                if isinstance(value, dict):
                    info = value
            elif target.id == "TOOLS" and isinstance(node.value, ast.List):
                for elt in node.value.elts:
                    if not isinstance(elt, ast.Dict):
                        continue
                    meta: dict[str, Any] = {}
                    for key, val in zip(elt.keys, elt.values, strict=True):
                        if not isinstance(key, ast.Constant):
                            continue
                        if key.value in ("name", "description", "parameters", "dangerous"):
                            with contextlib.suppress(ValueError, SyntaxError):
                                meta[key.value] = ast.literal_eval(val)
                        elif key.value in ("undo", "snapshot"):
                            meta.setdefault("undoable_keys", set()).add(key.value)
                    if "name" in meta:
                        if meta.get("undoable_keys") == {"undo", "snapshot"}:
                            meta["undoable"] = True
                        meta.pop("undoable_keys", None)
                        tools.append(meta)
    return info, tools


def coerce_and_validate(schema: dict[str, Any] | None, arguments: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    """Light JSON-schema check (required + basic types) with gentle coercion.

    Returns (arguments, error_message). Small models often send "5" instead of 5,
    so strings are converted when this is unambiguous.
    """
    schema = schema or {}
    props = schema.get("properties") or {}
    required = schema.get("required") or []
    args = dict(arguments)

    missing = [k for k in required if k not in args]
    if missing:
        return args, "paramètre(s) obligatoire(s) manquant(s) : " + ", ".join(missing)

    for key, value in list(args.items()):
        spec = props.get(key)
        if not isinstance(spec, dict):
            continue
        expected = spec.get("type")
        if not isinstance(expected, str) or expected not in _JSON_TYPES:
            continue

        if _matches_type(value, expected):
            continue
        if isinstance(value, str):
            text = value.strip()
            try:
                if expected == "integer":
                    args[key] = int(text)
                    continue
                if expected == "number":
                    args[key] = float(text)
                    continue
                if expected == "boolean" and text.lower() in ("true", "false"):
                    args[key] = text.lower() == "true"
                    continue
            except ValueError:
                pass
        if expected == "string" and isinstance(value, (int, float)) and not isinstance(value, bool):
            args[key] = str(value)
            continue
        return args, f"le paramètre '{key}' doit être de type {expected}"
    return args, None


def _truncate(text: str) -> str:
    if len(text) <= MAX_TOOL_RESULT_CHARS:
        return text
    return text[:MAX_TOOL_RESULT_CHARS] + f"\n…[résultat tronqué : {len(text)} caractères au total]"


class PluginManager:
    """Loads, reloads, and executes tools provided by Python files in plugins/."""

    def __init__(self) -> None:
        self.plugins: dict[str, LoadedPlugin] = {}
        self.tools: dict[str, LoadedTool] = {}

    def reload(self) -> list[dict[str, Any]]:
        """Scan plugins/ and load enabled plugins; inspect the others statically."""
        plugins_dir = storage.PLUGINS_DIR
        plugins_dir.mkdir(parents=True, exist_ok=True)
        enabled_ids = set(storage.get_config().get("enabled_plugins", []))

        self.plugins = {}
        self.tools = {}

        for py_file in sorted(plugins_dir.glob("*.py")):
            if py_file.name.startswith("_"):
                continue

            stem = py_file.stem
            try:
                info, static_tools = _inspect_source(py_file)
                pid = str(info.get("id") or stem)
                is_enabled = pid in enabled_ids or stem in enabled_ids

                if pid in self.plugins:
                    raise ImportError(
                        f"Identifiant de plugin en double '{pid}' "
                        f"(déjà utilisé par {Path(self.plugins[pid].file_path).name})."
                    )

                if not is_enabled:
                    # Not enabled: never execute the file, only show static metadata.
                    self.plugins[pid] = LoadedPlugin(
                        id=pid,
                        name=str(info.get("name") or pid),
                        description=str(info.get("description") or ""),
                        version=str(info.get("version") or "1.0.0"),
                        file_path=str(py_file),
                        enabled=False,
                        tools=[
                            LoadedTool(
                                plugin_id=pid,
                                name=str(t["name"]),
                                description=str(t.get("description", "")),
                                parameters=t.get("parameters") or {"type": "object", "properties": {}},
                                handler=_not_loaded,
                                dangerous=bool(t.get("dangerous", False)),
                                snapshot=None,
                                undo=None,
                            )
                            for t in static_tools
                        ],
                    )
                    continue

                module_name = f"user_plugin_{stem}"
                sys.modules.pop(module_name, None)
                spec = importlib.util.spec_from_file_location(module_name, str(py_file))
                if spec is None or spec.loader is None:
                    raise ImportError(f"Impossible de charger {py_file.name}")
                module = importlib.util.module_from_spec(spec)
                sys.modules[module_name] = module
                spec.loader.exec_module(module)

                live_info = getattr(module, "PLUGIN_INFO", {}) or {}
                raw_tools = getattr(module, "TOOLS", []) or []
                loaded_tools: list[LoadedTool] = []
                warnings: list[str] = []

                for t in raw_tools:
                    snapshot_fn = t.get("snapshot")
                    undo_fn = t.get("undo")
                    tool = LoadedTool(
                        plugin_id=pid,
                        name=str(t["name"]),
                        description=str(t.get("description", "")),
                        parameters=t.get("parameters", {"type": "object", "properties": {}}),
                        handler=t["handler"],
                        dangerous=bool(t.get("dangerous", False)),
                        snapshot=snapshot_fn if callable(snapshot_fn) else None,
                        undo=undo_fn if callable(undo_fn) else None,
                    )
                    loaded_tools.append(tool)
                    existing = self.tools.get(tool.name)
                    if existing is not None:
                        warnings.append(
                            f"Collision d'outil '{tool.name}' (déjà fourni par '{existing.plugin_id}') : ignoré."
                        )
                    else:
                        self.tools[tool.name] = tool

                self.plugins[pid] = LoadedPlugin(
                    id=pid,
                    name=str(live_info.get("name") or pid),
                    description=str(live_info.get("description") or ""),
                    version=str(live_info.get("version") or "1.0.0"),
                    file_path=str(py_file),
                    enabled=True,
                    error=" ".join(warnings) if warnings else None,
                    tools=loaded_tools,
                )
                for w in warnings:
                    log.warning("Plugin %s : %s", pid, w)
            except Exception as exc:
                log.exception("Échec du chargement du plugin %s", py_file.name)
                self.plugins[stem] = LoadedPlugin(
                    id=stem,
                    name=stem,
                    description="Erreur lors du chargement du plugin",
                    version="?",
                    file_path=str(py_file),
                    enabled=False,
                    error=str(exc),
                )

        return self.list_plugins()

    def list_plugins(self) -> list[dict[str, Any]]:
        cfg = storage.get_config()
        explicit = configured_plugin_permissions(cfg)
        result = []
        for p in self.plugins.values():
            result.append(
                {
                    "id": p.id,
                    "name": p.name,
                    "description": p.description,
                    "version": p.version,
                    "enabled": p.enabled,
                    "permission": explicit.get(p.id) or effective_plugin_permission(p.id, cfg),
                    "error": p.error,
                    "file": Path(p.file_path).name,
                    "tools": [
                        {
                            "name": t.name,
                            "description": t.description,
                            "parameters": t.parameters,
                            "dangerous": t.dangerous,
                            "undoable": t.undoable,
                            "permission": effective_tool_permission(t.name, p.id, cfg),
                            "configured": configured_tool_permissions(cfg).get(t.name, ""),
                        }
                        for t in p.tools
                    ],
                }
            )
        return result

    def get_enabled_tools(self) -> list[LoadedTool]:
        cfg = storage.get_config()
        allowed: list[LoadedTool] = []
        for tool in self.tools.values():
            if effective_tool_permission(tool.name, tool.plugin_id, cfg) != "block":
                allowed.append(tool)
        return allowed

    def _prepare(self, name: str, arguments: dict[str, Any] | None) -> tuple[LoadedTool | None, dict[str, Any], str | None]:
        tool = self.tools.get(name)
        if not tool:
            return None, {}, f"Erreur : l'outil '{name}' est introuvable ou son plugin est désactivé."
        if effective_tool_permission(tool.name, tool.plugin_id) == "block":
            if configured_tool_permissions().get(tool.name) == "block":
                return None, {}, f"Erreur : l'outil '{name}' est bloqué par les permissions."
            return None, {}, f"Erreur : le plugin '{tool.plugin_id}' est bloqué par les permissions."
        args, problem = coerce_and_validate(tool.parameters, arguments or {})
        if problem:
            return tool, args, f"Erreur : arguments invalides pour '{name}' : {problem}."
        return tool, args, None

    def execute_tool(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        tool, args, error = self._prepare(name, arguments)
        if error or tool is None:
            return error or ""
        try:
            res = tool.handler(args)
            return _truncate(res if isinstance(res, str) else str(res))
        except Exception as exc:
            log.exception("Outil %s en échec", name)
            return f"Erreur lors de l'exécution de '{name}' : {exc}"

    async def execute_tool_async(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        """Execute a tool without blocking the event loop, with timeout and size limit."""
        tool, args, error = self._prepare(name, arguments)
        if error or tool is None:
            return error or ""
        try:
            if inspect.iscoroutinefunction(tool.handler):
                coro = tool.handler(args)
            else:
                coro = asyncio.to_thread(tool.handler, args)
            res = await asyncio.wait_for(coro, timeout=TOOL_TIMEOUT_SECONDS)
            return _truncate(res if isinstance(res, str) else str(res))
        except TimeoutError:
            log.warning("Outil %s : délai dépassé (%ss)", name, TOOL_TIMEOUT_SECONDS)
            return f"Erreur : l'outil '{name}' a dépassé le délai de {int(TOOL_TIMEOUT_SECONDS)} s."
        except Exception as exc:
            log.exception("Outil %s en échec", name)
            return f"Erreur lors de l'exécution de '{name}' : {exc}"

    async def snapshot_tool_async(self, name: str, arguments: dict[str, Any]) -> tuple[Any, bool]:
        """Capture undo data before running a tool. Returns (snapshot, undoable)."""
        tool = self.tools.get(name)
        if tool is None or not callable(tool.snapshot) or not callable(tool.undo):
            return None, False
        try:
            if inspect.iscoroutinefunction(tool.snapshot):
                coro = tool.snapshot(arguments)
            else:
                coro = asyncio.to_thread(tool.snapshot, arguments)
            snapshot = await asyncio.wait_for(coro, timeout=TOOL_TIMEOUT_SECONDS)
            if snapshot is None:
                return None, False
            return snapshot, True
        except Exception:
            log.exception("Instantané impossible pour l'outil %s", name)
            return None, False

    async def undo_tool_async(self, name: str, snapshot: Any) -> str:
        """Apply a tool's undo handler to a previously captured snapshot."""
        tool = self.tools.get(name)
        if tool is None:
            return f"Erreur : l'outil '{name}' n'est pas disponible (plugin désactivé ou supprimé)."
        if not callable(tool.undo):
            return f"Erreur : l'outil '{name}' ne peut pas être annulé."
        try:
            if inspect.iscoroutinefunction(tool.undo):
                coro = tool.undo(snapshot)
            else:
                coro = asyncio.to_thread(tool.undo, snapshot)
            res = await asyncio.wait_for(coro, timeout=TOOL_TIMEOUT_SECONDS)
            return str(res)
        except TimeoutError:
            return f"Erreur : l'annulation de '{name}' a dépassé le délai de {int(TOOL_TIMEOUT_SECONDS)} s."
        except Exception as exc:
            log.exception("Annulation de l'outil %s en échec", name)
            return f"Erreur lors de l'annulation de '{name}' : {exc}"


plugin_manager = PluginManager()
