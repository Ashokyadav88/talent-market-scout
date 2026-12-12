"""Graph definition: the whole agent's control flow in one place.

    START -> intake
    intake  --route_after_intake-->  clarify | plan          (decision 1: Request clear?)
    clarify -> intake                                         (resume with answers, re-assess)
    plan    --route_after_plan-->    review_plan | fetch     (optional second pause)
    review_plan -> fetch
    fetch   --route_after_fetch-->   broaden | prepare_analysis  (decision 2: Enough postings?)
    broaden -> fetch                                          (at most 2 retries)
    prepare_analysis --fan_out_batches--> Send(analyse_batch) x N | write_brief
    analyse_batch -> write_brief                              (fan-in: waits for all batches)
    write_brief -> END
"""
from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from . import nodes
from .state import ScoutContext, ScoutState


def build_graph(checkpointer=None, store=None):
    g = StateGraph(ScoutState, context_schema=ScoutContext)

    g.add_node("intake", nodes.intake)
    g.add_node("clarify", nodes.clarify)
    g.add_node("plan", nodes.plan)
    g.add_node("review_plan", nodes.review_plan)
    g.add_node("fetch", nodes.fetch)
    g.add_node("broaden", nodes.broaden)
    g.add_node("prepare_analysis", nodes.prepare_analysis)
    g.add_node("analyse_batch", nodes.analyse_batch)
    g.add_node("write_brief", nodes.write_brief)

    g.add_edge(START, "intake")
    g.add_conditional_edges("intake", nodes.route_after_intake, {"clarify": "clarify", "plan": "plan"})
    g.add_edge("clarify", "intake")
    g.add_conditional_edges("plan", nodes.route_after_plan, {"review_plan": "review_plan", "fetch": "fetch"})
    g.add_edge("review_plan", "fetch")
    g.add_conditional_edges("fetch", nodes.route_after_fetch,
                            {"broaden": "broaden", "prepare_analysis": "prepare_analysis"})
    g.add_edge("broaden", "fetch")
    g.add_conditional_edges("prepare_analysis", nodes.fan_out_batches, ["analyse_batch", "write_brief"])
    g.add_edge("analyse_batch", "write_brief")
    g.add_edge("write_brief", END)

    return g.compile(checkpointer=checkpointer or MemorySaver(), store=store)
