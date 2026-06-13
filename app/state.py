"""
app/state.py
------------
Defines the shared state TypedDict that flows between every node in the
LangGraph StateGraph.  Every field is documented so the graph logic is easy
to follow.
"""

from __future__ import annotations

from typing import Annotated, List, Optional
from typing_extensions import TypedDict
import operator


# Individual document chunk returned by the retriever 

class DocumentChunk(TypedDict):
    content: str          # raw text of the chunk
    source: str           # filename or URL
    chunk_id: str         # unique id (source + chunk index)
    score: float          # cosine-similarity score from vector store


#  Per-answer feedback stored in memory

class FeedbackEntry(TypedDict):
    query_id: str
    rating: str           # "up" | "down"
    comment: Optional[str]


# Main graph state 

class GraphState(TypedDict):
    # --- inputs ---
    query_id: str                    # UUID for this request
    original_query: str              # user's raw question
    session_id: Optional[str]        # for conversation memory (bonus)
    chat_history: List[dict]         # prior turns  [{"role": ..., "content": ...}]

    # --- query analysis ---
    rewritten_query: str             # expanded / clarified query sent to retriever

    # --- retrieval ---
    retrieved_chunks: List[DocumentChunk]

    # --- grading ---
    relevant_chunks: List[DocumentChunk]   # subset that passed the grader
    grading_notes: str                     # brief LLM explanation of decisions

    # --- generation ---
    answer: str
    citations: List[str]             # unique sources referenced in the answer
    hallucination_check: Optional[str]     # "supported" | "unsupported" (bonus node)

    # --- routing / control flow ---
    retry_count: int                 # how many query-rewrite loops so far
    fallback_used: bool              # True if web-search fallback was used
    web_search_results: List[dict]   # raw results from Tavily (bonus)
    error: Optional[str]             # propagate error messages to API layer
