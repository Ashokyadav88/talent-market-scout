"""Typed graph state.

`ScoutState` is the single source of truth that flows through the graph and is
saved by the checkpointer after every step (which is what makes pause/resume work).

Only JSON-friendly values (str, int, list, dict) are stored, so every checkpoint
serialises cleanly. Pydantic models are validated at node boundaries
(`SearchPlan.model_validate(state["plan"])` etc.).

Fields marked `Annotated[..., operator.add]` use an *append* reducer: when a node
returns `{"errors": ["x"]}` it is appended rather than overwriting. That is required
for the parallel `Send` batches, which all write to `batch_results` at the same time.
"""
from __future__ import annotations

import operator
from dataclasses import dataclass, field
from typing import Annotated, Any, Callable, TypedDict


class ScoutState(TypedDict, total=False):
    # ---- Input --------------------------------------------------------- #
    request: str                 # raw hiring request, e.g. "Engineer, Texas"
    review_plan: bool            # True -> second pause: user approves/edits the search plan

    # ---- Intake (Step 1) ----------------------------------------------- #
    role: str                    # normalised role, e.g. "Software Engineer"
    location: str                # normalised location, e.g. "Austin, Texas"
    country_code: str            # Adzuna country code -> also fixes the salary currency
    currency: str                # currency the brief reports in (local currency of the country)
    seniority: str | None        # optional detail
    work_mode: str               # remote / hybrid / onsite / any
    preferences: dict            # long-term memory loaded from the Store

    # ---- Clarification (Step 2, human-in-the-loop) --------------------- #
    is_clear: bool               # routing flag for the "Request clear?" decision
    pending_questions: list[str] # questions to show at the pause (1-3)
    clarify_round: int           # how many times we have asked (caps the loop)
    qa: Annotated[list[dict], operator.add]          # [{"question","answer"}] - audit trail
    assumptions: Annotated[list[str], operator.add]  # defaults the agent chose, shown in run notes

    # ---- Plan + fetch (Step 3) ----------------------------------------- #
    plan: dict                   # SearchPlan.model_dump()
    plan_review: str             # "approved" / "edited: ..." / "not requested"
    fetch_attempt: int           # 1 = first fetch, 2-3 = broadened retries
    postings: dict[str, dict]    # unique postings keyed by Adzuna id (deduped)
    relevant_ids: list[str]      # ids whose title matches the role
    reported_total: int | None   # Adzuna's total count for the main query
    search_attempts: Annotated[list[dict], operator.add]
    last_fetch_had_success: bool # False when every API call failed (don't broaden blindly)

    # ---- Analysis (Step 4) --------------------------------------------- #
    n_batches: int
    batch_results: Annotated[list[dict], operator.add]  # one item per parallel batch

    # ---- Output (Step 5) ----------------------------------------------- #
    brief: dict                  # MarketBrief.model_dump(mode="json")
    brief_markdown: str

    # ---- Diagnostics --------------------------------------------------- #
    errors: Annotated[list[str], operator.add]
    llm_events: Annotated[list[str], operator.add]


class BatchInput(TypedDict):
    """Private input for one `analyse_batch` task created by `Send`."""

    batch_no: int
    n_batches: int
    role: str
    location: str
    currency: str
    postings: list[dict]


@dataclass
class ScoutContext:
    """Run-time dependencies injected into nodes (not checkpointed).

    Passed as `graph.invoke(..., context=ScoutContext(...))` and read in nodes via
    `runtime.context`. Keeping the LLM and HTTP client here (instead of globals)
    lets tests swap in fakes with no network access.
    """

    llm: Any
    client: Any
    settings: Any
    user_id: str = "default"
    on_memory_saved: Callable[[], None] | None = None
    progress: Callable[[str], None] | None = field(default=None)
