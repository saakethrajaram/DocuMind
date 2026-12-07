"""LangGraph agent: route -> (rag | calc | direct). Acyclic by design, so step count is bounded.

Extend this: add a plan-and-execute node for multi-company questions, a SQL tool over extracted
metrics, retry edges with a hard step cap, and per-step tracing.
"""

from __future__ import annotations

import json
import logging
import re
from typing import TypedDict

from documind.agents.tools import safe_eval
from documind.generation.rag import RAGPipeline

log = logging.getLogger(__name__)

ROUTER_SYSTEM = """Classify the user question. Reply with JSON only: {"route": "<rag|calc|direct>"}.
rag    = needs facts from the filings
calc   = needs facts from the filings AND arithmetic (growth rates, ratios, differences)
direct = general question needing no filings"""

CALC_SYSTEM = """Given context passages and a question, output ONE arithmetic expression using only
numbers found in the context (e.g. (394.3 - 365.8) / 365.8 * 100). Output the expression only."""


class AgentState(TypedDict, total=False):
    question: str
    route: str
    answer: str
    steps: list[str]
    sources: list[dict]


def build_graph(pipeline: RAGPipeline):
    from langgraph.graph import END, START, StateGraph

    llm = pipeline.llm

    def route_node(state: AgentState) -> AgentState:
        raw = llm.generate(ROUTER_SYSTEM, state["question"], max_tokens=50).text
        m = re.search(r"\{.*\}", raw, re.S)
        try:
            route = json.loads(m.group(0))["route"] if m else "rag"
        except (json.JSONDecodeError, KeyError):
            route = "rag"
        route = route if route in {"rag", "calc", "direct"} else "rag"
        return {"route": route, "steps": [f"route={route}"]}

    def rag_node(state: AgentState) -> AgentState:
        a = pipeline.answer(state["question"])
        return {"answer": a.text, "sources": a.sources, "steps": state["steps"] + ["rag"]}

    def calc_node(state: AgentState) -> AgentState:
        from documind.generation.rag import format_context

        hits = pipeline.retriever.retrieve(state["question"], k=6)
        expr = (
            llm.generate(
                CALC_SYSTEM, f"Context:\n{format_context(hits)}\n\nQuestion: {state['question']}", max_tokens=100
            )
            .text.strip()
            .strip("`")
        )
        steps = state["steps"] + ["retrieve", f"expr={expr}"]
        try:
            value = safe_eval(expr)
            extra = f"A calculator computed `{expr}` = {value:.4f}. Use this value; do not recompute.\n\n"
        except Exception as e:  # noqa: BLE001 - tool errors must not crash the agent
            log.warning("calculator failed: %s", e)
            extra, steps = "", steps + ["calc_error"]
        a = pipeline.answer_from_hits(state["question"], hits, extra=extra)
        return {"answer": a.text, "sources": a.sources, "steps": steps}

    def direct_node(state: AgentState) -> AgentState:
        r = llm.generate("Answer briefly and accurately.", state["question"], max_tokens=300)
        return {"answer": r.text, "sources": [], "steps": state["steps"] + ["direct"]}

    g = StateGraph(AgentState)
    g.add_node("route", route_node)
    g.add_node("rag", rag_node)
    g.add_node("calc", calc_node)
    g.add_node("direct", direct_node)
    g.add_edge(START, "route")
    g.add_conditional_edges("route", lambda s: s["route"], {"rag": "rag", "calc": "calc", "direct": "direct"})
    for n in ("rag", "calc", "direct"):
        g.add_edge(n, END)
    return g.compile()
