"""Token usage tracking (real counts when the provider gives them, estimates otherwise)."""

from __future__ import annotations

import math
import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

CHARS_PER_TOKEN = 3.5  # moyenne raisonnable pour du texte français/anglais


def estimate_tokens(text: str) -> int:
    """Rough token estimate (used when the server does not report real counts)."""
    return max(0, math.ceil(len(text or "") / CHARS_PER_TOKEN))


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    total = 0
    for m in messages:
        total += 4 + estimate_tokens(str(m.get("content") or ""))
        for call in m.get("tool_calls") or []:
            total += estimate_tokens(str(call.get("name", ""))) + estimate_tokens(str(call.get("arguments", "")))
    return total


@dataclass
class UsageTracker:
    """Accumulates token usage over all the model calls of one chat request."""

    context_limit: int | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    last_prompt_tokens: int = 0
    last_completion_tokens: int = 0
    calls: int = 0
    exact: bool = True
    generation_seconds: float = 0.0  # temps de génération annoncé par le serveur
    model_seconds: float = 0.0  # temps mesuré autour des appels au modèle
    _got_real: bool = field(default=False, repr=False)
    _t0: float = field(default_factory=time.monotonic, repr=False)

    # --- appelé par l'agent autour de chaque appel au modèle ---
    def begin_call(self) -> None:
        self._got_real = False

    def end_call(self, messages: list[dict[str, Any]], output_text: str, seconds: float = 0.0) -> None:
        self.calls += 1
        self.model_seconds += max(0.0, seconds)
        if not self._got_real:  # le serveur n'a rien annoncé : on estime
            self.exact = False
            self._add(estimate_messages_tokens(messages), estimate_tokens(output_text))

    # --- appelé par les fournisseurs quand le serveur donne les vrais chiffres ---
    def record(self, prompt_tokens: int | None, completion_tokens: int | None, generation_seconds: float | None = None) -> None:
        if prompt_tokens is None and completion_tokens is None:
            return
        self._got_real = True
        self._add(int(prompt_tokens or 0), int(completion_tokens or 0))
        if generation_seconds and generation_seconds > 0:
            self.generation_seconds += generation_seconds

    def _add(self, prompt: int, completion: int) -> None:
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.last_prompt_tokens = prompt
        self.last_completion_tokens = completion

    def to_dict(self) -> dict[str, Any]:
        seconds = self.generation_seconds or self.model_seconds
        tps = round(self.completion_tokens / seconds, 1) if seconds > 0 and self.completion_tokens else None
        context_used = self.last_prompt_tokens + self.last_completion_tokens
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "context_used": context_used,
            "context_limit": self.context_limit,
            "tokens_per_second": tps,
            "elapsed_seconds": round(time.monotonic() - self._t0, 1),
            "calls": self.calls,
            "exact": self.exact,
        }


# Tracker de la requête en cours (les fournisseurs y écrivent sans changer leurs signatures).
usage_var: ContextVar[UsageTracker | None] = ContextVar("baub_usage", default=None)


def record_usage(prompt_tokens: int | None, completion_tokens: int | None, generation_seconds: float | None = None) -> None:
    tracker = usage_var.get()
    if tracker is not None:
        tracker.record(prompt_tokens, completion_tokens, generation_seconds)


def _new_bucket(**extra: Any) -> dict[str, Any]:
    return {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, **extra}


def summarize_usage(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate saved usage entries: totals, per model and per day (last 30 days)."""
    totals: dict[str, Any] = {
        "requests": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "calls": 0,
        "elapsed_seconds": 0.0,
        "exact_requests": 0,
    }
    by_model: dict[str, dict[str, Any]] = {}
    by_day: dict[str, dict[str, Any]] = {}
    count = 0
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        count += 1
        prompt = max(0, int(entry.get("prompt_tokens") or 0))
        completion = max(0, int(entry.get("completion_tokens") or 0))
        elapsed = max(0.0, float(entry.get("elapsed_seconds") or 0))
        model_id = str(entry.get("model_id") or entry.get("model_name") or "?")
        day = str(entry.get("ts") or "")[:10] or "?"

        totals["requests"] += 1
        totals["prompt_tokens"] += prompt
        totals["completion_tokens"] += completion
        totals["total_tokens"] += prompt + completion
        totals["calls"] += max(0, int(entry.get("calls") or 0))
        totals["elapsed_seconds"] += elapsed
        totals["exact_requests"] += 1 if bool(entry.get("exact", True)) else 0

        model = by_model.setdefault(
            model_id,
            {
                "model_id": model_id,
                "model_name": str(entry.get("model_name") or model_id),
                "provider": str(entry.get("provider") or ""),
                **_new_bucket(),
            },
        )
        day_bucket = by_day.setdefault(day, {"day": day, **_new_bucket()})
        for bucket in (model, day_bucket):
            bucket["requests"] += 1
            bucket["prompt_tokens"] += prompt
            bucket["completion_tokens"] += completion
            bucket["total_tokens"] += prompt + completion

    totals["elapsed_seconds"] = round(totals["elapsed_seconds"], 1)
    return {
        "totals": totals,
        "by_model": sorted(by_model.values(), key=lambda m: (-m["total_tokens"], m["model_name"])),
        "by_day": [by_day[d] for d in sorted(by_day)][-30:],
        "entries": count,
    }
