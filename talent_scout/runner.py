"""`ScoutSession`: a thin driver around the compiled graph, shared by CLI and UI.

    session = ScoutSession.create()
    step = session.start("Engineer, Texas")        # -> Step(kind="clarify", payload={questions...})
    step = session.resume({"0": "Software", ...})   # -> Command(resume=...) on the same thread_id
    step.kind == "done"; step.brief, step.markdown

Every run uses a fresh `thread_id`. The checkpointer stores the state under that id,
so `resume` continues the paused run exactly where it stopped.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from .adzuna import AdzunaClient
from .config import Settings, get_settings
from .graph import build_graph
from .memory import make_store, persist_store
from .state import ScoutContext

NODE_LABELS = {
    "intake": "Understanding the request",
    "clarify": "Applying your answers",
    "plan": "Planning the search",
    "review_plan": "Search plan reviewed",
    "fetch": "Fetching postings from Adzuna (tool calls)",
    "broaden": "Too few postings - broadening the search",
    "prepare_analysis": "Preparing batches",
    "analyse_batch": "Analysing a batch of postings",
    "write_brief": "Writing the market brief",
}


@dataclass
class Step:
    kind: str                         # "clarify" | "plan_review" | "done"
    payload: dict = field(default_factory=dict)
    brief: dict | None = None
    markdown: str | None = None
    values: dict = field(default_factory=dict)


class ScoutSession:
    def __init__(self, graph, context: ScoutContext, store=None, settings: Settings | None = None) -> None:
        self.graph = graph
        self.context = context
        self.store = store
        self.settings = settings or context.settings
        self.thread_id = str(uuid.uuid4())
        self.progress_log: list[str] = []

    # ------------------------------------------------------------------ #
    @classmethod
    def create(cls, llm=None, client=None, settings: Settings | None = None, user_id: str = "default",
               graph=None, store=None, progress: Callable[[str], None] | None = None) -> "ScoutSession":
        settings = settings or get_settings()
        if llm is None:
            from .llm import ScoutLLM
            llm = ScoutLLM(settings)
        client = client or AdzunaClient(settings)
        store = store if store is not None else make_store(settings.memory_file)
        graph = graph or build_graph(MemorySaver(), store)
        ctx = ScoutContext(llm=llm, client=client, settings=settings, user_id=user_id, progress=progress,
                           on_memory_saved=lambda: persist_store(store, settings.memory_file))
        return cls(graph, ctx, store, settings)

    @property
    def config(self) -> dict:
        return {"configurable": {"thread_id": self.thread_id}, "recursion_limit": 60}

    def _run(self, inp: Any) -> Step:
        for update in self.graph.stream(inp, self.config, context=self.context, stream_mode="updates"):
            for node in update:
                if node.startswith("__"):
                    continue
                label = NODE_LABELS.get(node, node)
                self.progress_log.append(label)
                if self.context.progress:
                    self.context.progress(label)
        snap = self.graph.get_state(self.config)
        if snap.interrupts:
            value = snap.interrupts[0].value
            return Step(kind=value.get("type", "clarify"), payload=value, values=dict(snap.values))
        v = dict(snap.values)
        return Step(kind="done", brief=v.get("brief"), markdown=v.get("brief_markdown"), values=v)

    def start(self, request: str, review_plan: bool = False) -> Step:
        self.thread_id = str(uuid.uuid4())
        self.progress_log = []
        return self._run({"request": request, "review_plan": review_plan})

    def resume(self, value: Any) -> Step:
        return self._run(Command(resume=value))
