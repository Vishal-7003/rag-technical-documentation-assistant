"""
app/graph.py
------------
Assembles the LangGraph StateGraph for the self-corrective RAG pipeline.

Graph topology
──────────────
                    ┌────────────────────┐
                    │   query_analysis   │◄─────────────────────────────────┐
                    └────────┬───────────┘                                  │
                             │                                              │ (rewrite_query)
                    ┌────────▼───────────┐                      ┌──────────┴─────────┐
                    │     retrieval      │                      │  increment_retry   │
                    └────────┬───────────┘                      └──────────▲─────────┘
                             │                                              │
                    ┌────────▼───────────┐                                 │
                    │  document_grading  │─────────────────────────────────┘
                    └────────┬───────────┘
                             │
              ┌──────────────┼──────────────┬──────────────┐
              │(generate)    │(web_fallback) │(give_up)     │
       ┌──────▼──────┐ ┌────▼──────┐  ┌────▼──────┐
       │  generation │ │web_search │  │  give_up  │
       └──────┬──────┘ └────┬──────┘  └─────┬─────┘
              │             │ (→generation)   │
              └──────┬──────┘                │
                     │                       │
              ┌──────▼────────────┐          │
              │hallucination_check│          │
              └──────┬────────────┘          │
                     │                       │
                     └────────────┬──────────┘
                                  │
                                [END]
"""

from __future__ import annotations

from functools import lru_cache

from langgraph.graph import END, StateGraph

from app.nodes import (
    document_grading,
    generation,
    give_up,
    hallucination_check,
    increment_retry,
    query_analysis,
    retrieval,
    route_after_grading,
    web_search_fallback,
)
from app.state import GraphState


@lru_cache(maxsize=1)
def build_graph():
    """Build and compile the LangGraph StateGraph.

    Cached so the graph is constructed once per process.
    """
    g = StateGraph(GraphState)

    #  Register nodes 
    g.add_node("query_analysis", query_analysis)
    g.add_node("retrieval", retrieval)
    g.add_node("document_grading", document_grading)
    g.add_node("increment_retry", increment_retry)
    g.add_node("generation", generation)
    g.add_node("check_hallucination", hallucination_check)
    g.add_node("web_search_fallback", web_search_fallback)
    g.add_node("give_up", give_up)

    #  Entry point 
    g.set_entry_point("query_analysis")

    #  Deterministic edges
    g.add_edge("query_analysis", "retrieval")
    g.add_edge("retrieval", "document_grading")
    g.add_edge("increment_retry", "query_analysis")   # loop back for rewrite
    g.add_edge("web_search_fallback", "generation")   # web results → generate
    g.add_edge("give_up", END)

    # After generation always run hallucination check
    g.add_edge("generation", "check_hallucination")
    g.add_edge("check_hallucination", END)

    # Conditional edge after grading 
    g.add_conditional_edges(
        "document_grading",
        route_after_grading,
        {
            "generate": "generation",
            "rewrite_query": "increment_retry",
            "web_fallback": "web_search_fallback",
            "give_up": "give_up",
        },
    )

    return g.compile()
