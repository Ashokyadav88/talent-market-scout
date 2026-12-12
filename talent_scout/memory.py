"""Long-term memory (bonus requirement) using a LangGraph `Store`.

The checkpointer remembers ONE run (thread). The Store remembers things ACROSS runs,
keyed by namespace, here ("users", <user_id>) -> "preferences".

We use LangGraph's `InMemoryStore` and mirror it to `.data/memory.json` so the
preferences survive a restart of the CLI or Streamlit app. In production you would
swap in `PostgresStore` with no change to node code.
"""
from __future__ import annotations

import json
from pathlib import Path

from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

PREF_KEY = "preferences"


def _ns(user_id: str) -> tuple[str, str]:
    return ("users", user_id)


def load_preferences(store: BaseStore | None, user_id: str) -> dict:
    if store is None:
        return {}
    item = store.get(_ns(user_id), PREF_KEY)
    return dict(item.value) if item else {}


def save_preferences(store: BaseStore | None, user_id: str, updates: dict) -> None:
    if store is None:
        return
    current = load_preferences(store, user_id)
    current.update({k: v for k, v in updates.items() if v})
    store.put(_ns(user_id), PREF_KEY, current)


def make_store(path: Path) -> InMemoryStore:
    store = InMemoryStore()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        for user_id, prefs in data.items():
            store.put(_ns(user_id), PREF_KEY, prefs)
    except (OSError, ValueError, AttributeError):
        pass
    return store


def persist_store(store: BaseStore, path: Path) -> None:
    data = {item.namespace[1]: item.value for item in store.search(("users",), limit=1000)
            if item.key == PREF_KEY and len(item.namespace) == 2}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except OSError:
        pass


def clear_preferences(store: BaseStore, user_id: str) -> None:
    store.delete(_ns(user_id), PREF_KEY)
