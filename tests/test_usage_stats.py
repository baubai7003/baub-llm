import storage
from usage import summarize_usage


def _entry(prompt, completion, day="2026-12-21", model_id="m1", model_name="Modèle 1", provider="ollama", exact=True):
    return {
        "ts": f"{day}T10:00:00",
        "model_id": model_id,
        "model_name": model_name,
        "provider": provider,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "calls": 1,
        "elapsed_seconds": 1.5,
        "exact": exact,
    }


def test_summarize_usage_totals_by_model_and_by_day():
    entries = [
        _entry(100, 20),
        _entry(50, 10, day="2026-12-22"),
        _entry(10, 5, model_id="m2", model_name="Modèle 2", provider="openai_compatible", exact=False),
        "bruit",  # entrée invalide ignorée
    ]
    s = summarize_usage(entries)
    assert s["entries"] == 3
    assert s["totals"] == {
        "requests": 3,
        "prompt_tokens": 160,
        "completion_tokens": 35,
        "total_tokens": 195,
        "calls": 3,
        "elapsed_seconds": 4.5,
        "exact_requests": 2,
    }
    assert [m["model_id"] for m in s["by_model"]] == ["m1", "m2"]
    assert s["by_model"][0]["total_tokens"] == 180 and s["by_model"][0]["provider"] == "ollama"
    assert [d["day"] for d in s["by_day"]] == ["2026-12-21", "2026-12-22"]
    assert s["by_day"][0]["total_tokens"] == 135


def test_summarize_usage_empty():
    s = summarize_usage([])
    assert s["totals"]["requests"] == 0 and s["by_model"] == [] and s["by_day"] == []


def test_usage_entries_are_appended_trimmed_and_cleared(isolated_storage, monkeypatch):
    monkeypatch.setattr(storage, "USAGE_MAX_ENTRIES", 3)
    for i in range(5):
        storage.append_usage_entry(_entry(i, i))
    entries = storage.get_usage_entries()
    assert [e["prompt_tokens"] for e in entries] == [2, 3, 4]
    storage.clear_usage_entries()
    assert storage.get_usage_entries() == []
