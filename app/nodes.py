"""
app/nodes.py
------------
Each function here is a LangGraph node.  Nodes receive the full GraphState
and return a *partial* dict that gets merged back into the state.

Node execution order (happy path):
  query_analysis → retrieval → document_grading → generation

Self-correction loop (when grader finds no relevant docs):
  document_grading → query_analysis (rewrite) → retrieval → document_grading
                  (up to MAX_RETRIES times, then fallback)

Bonus nodes (if configured):
  hallucination_check  – verifies answer is grounded in context
  web_search_fallback  – Tavily search when vector store has nothing
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Dict, List

from langchain_core.messages import HumanMessage, SystemMessage

from app.config import settings
from app.llm import get_llm
from app.state import DocumentChunk, GraphState
from app.vector_store import get_store


# Node 1 – Query Analysis

_QUERY_ANALYSIS_PROMPT = """You are a query-analysis assistant for a technical documentation search system.

Given a user question, your job is to:
1. Rewrite it to maximise retrieval recall: expand acronyms, add synonyms, clarify pronouns, and make implicit concepts explicit.
2. Classify the query type as one of: conceptual | how-to | troubleshooting | api-reference | other.

Return ONLY valid JSON in this exact schema (no markdown fences, no extra keys):
{{
  "rewritten_query": "<improved query>",
  "query_type": "<type>"
}}

Original question: {query}
"""


def query_analysis(state: GraphState) -> Dict[str, Any]:
    """Rewrite and classify the user query."""
    # On retries we feed the already-rewritten query back in for further expansion
    source_query = (
        state.get("rewritten_query") or state["original_query"]
        if state.get("retry_count", 0) > 0
        else state["original_query"]
    )

    llm = get_llm()
    prompt = _QUERY_ANALYSIS_PROMPT.format(query=source_query)
    response = llm.invoke([HumanMessage(content=prompt)])

    try:
        parsed = json.loads(response.content)
        rewritten = parsed.get("rewritten_query", source_query)
    except (json.JSONDecodeError, AttributeError):
        # Graceful degradation: use the raw response or original query
        rewritten = response.content.strip() or source_query

    return {"rewritten_query": rewritten}

# Node 2 – Retrieval

def retrieval(state: GraphState) -> Dict[str, Any]:
    """Search the vector store with the (rewritten) query."""
    query = state.get("rewritten_query") or state["original_query"]
    store = get_store()
    chunks = store.search(query, top_k=settings.top_k)
    return {"retrieved_chunks": chunks}

# Node 3 – Document Grading

_GRADING_PROMPT = """You are a relevance grader for a technical documentation RAG system.

User question: {question}

Below are retrieved document chunks. For each chunk, decide if it is RELEVANT or IRRELEVANT to the question.
A chunk is relevant if it contains information that could help answer the question, even partially.

Return ONLY valid JSON – no markdown, no preamble:
{{
  "grades": [
    {{"chunk_id": "<id>", "verdict": "relevant" | "irrelevant", "reason": "<one sentence>"}},
    ...
  ],
  "summary": "<1-2 sentence overall assessment>"
}}

Chunks:
{chunks}
"""


def document_grading(state: GraphState) -> Dict[str, Any]:
    """Grade each retrieved chunk; keep only relevant ones."""
    question = state["original_query"]
    chunks: List[DocumentChunk] = state.get("retrieved_chunks", [])

    if not chunks:
        return {
            "relevant_chunks": [],
            "grading_notes": "No chunks were retrieved.",
        }

    chunks_text = "\n\n".join(
        f"[chunk_id: {c['chunk_id']}]\n{c['content']}" for c in chunks
    )
    prompt = _GRADING_PROMPT.format(question=question, chunks=chunks_text)

    llm = get_llm()
    response = llm.invoke([HumanMessage(content=prompt)])

    relevant: List[DocumentChunk] = []
    notes = ""

    try:
        parsed = json.loads(response.content)
        grades = {g["chunk_id"]: g["verdict"] for g in parsed.get("grades", [])}
        notes = parsed.get("summary", "")
        relevant = [c for c in chunks if grades.get(c["chunk_id"]) == "relevant"]
    except (json.JSONDecodeError, KeyError):
        # If parsing fails, pass all chunks through (fail-open)
        relevant = chunks
        notes = "Grading parse error – all chunks passed through."

    return {"relevant_chunks": relevant, "grading_notes": notes}


# Node 4 – Generation

_GENERATION_SYSTEM = """You are a precise technical documentation assistant.
Answer the user's question based ONLY on the provided context chunks.
- Be concise and accurate.
- If the context doesn't fully answer the question, say so clearly rather than guessing.
- Always cite your sources using [source_name] inline.
- Use markdown formatting for code blocks, lists, and emphasis."""

_GENERATION_PROMPT = """Context chunks:
{context}

{history_section}Question: {question}

Answer:"""


def generation(state: GraphState) -> Dict[str, Any]:
    """Generate the final answer grounded in relevant chunks."""
    question = state["original_query"]
    chunks: List[DocumentChunk] = state.get("relevant_chunks", [])
    history = state.get("chat_history", [])

    # Build context string with source tags
    context_parts = []
    citations = []
    for c in chunks:
        context_parts.append(f"[{c['source']}]\n{c['content']}")
        if c["source"] not in citations:
            citations.append(c["source"])
    context = "\n\n---\n\n".join(context_parts) if context_parts else "No relevant context found."

    # Optionally prepend recent chat history
    history_section = ""
    if history:
        turns = history[-4:]  # last 2 exchanges
        history_section = "Previous conversation:\n"
        for turn in turns:
            role = "User" if turn.get("role") == "user" else "Assistant"
            history_section += f"{role}: {turn.get('content', '')}\n"
        history_section += "\n"

    prompt_text = _GENERATION_PROMPT.format(
        context=context,
        history_section=history_section,
        question=question,
    )

    llm = get_llm()
    messages = [
        SystemMessage(content=_GENERATION_SYSTEM),
        HumanMessage(content=prompt_text),
    ]
    response = llm.invoke(messages)

    return {
        "answer": response.content,
        "citations": citations,
    }


# Bonus Node – Hallucination Check

_HALLUCINATION_PROMPT = """You are a fact-checker for an AI assistant.

Given a generated answer and the source context it was based on, determine if the answer is
SUPPORTED (every factual claim is grounded in the context) or UNSUPPORTED (contains hallucinations).

Context:
{context}

Generated answer:
{answer}

Return ONLY valid JSON:
{{"verdict": "supported" | "unsupported", "issues": "<brief note or empty string>"}}
"""


def hallucination_check(state: GraphState) -> Dict[str, Any]:
    """Verify the generated answer is supported by the context (bonus node)."""
    chunks = state.get("relevant_chunks", [])
    answer = state.get("answer", "")

    if not chunks or not answer:
        return {"hallucination_check": "skipped"}

    context = "\n\n".join(c["content"] for c in chunks)
    prompt = _HALLUCINATION_PROMPT.format(context=context, answer=answer)

    llm = get_llm()
    response = llm.invoke([HumanMessage(content=prompt)])

    try:
        parsed = json.loads(response.content)
        verdict = parsed.get("verdict", "supported")
    except (json.JSONDecodeError, AttributeError):
        verdict = "supported"

    return {"hallucination_check": verdict}


# Bonus Node – Web Search Fallback

def web_search_fallback(state: GraphState) -> Dict[str, Any]:
    """Fall back to Tavily web search when the vector store has nothing relevant."""
    if not settings.use_tavily:
        return {
            "answer": "I couldn't find relevant information in the documentation corpus and no web search is configured.",
            "citations": [],
            "fallback_used": True,
        }

    try:
        from tavily import TavilyClient  # type: ignore
        client = TavilyClient(api_key=settings.tavily_api_key)
        query = state.get("rewritten_query") or state["original_query"]
        results = client.search(query=query, max_results=3)

        web_chunks = []
        sources = []
        for r in results.get("results", []):
            web_chunks.append(f"[{r['url']}]\n{r.get('content', '')}")
            sources.append(r["url"])

        # Feed web results into the generation node's context
        # We create synthetic DocumentChunks
        synthetic_chunks: List[DocumentChunk] = [
            DocumentChunk(
                content=r.get("content", ""),
                source=r["url"],
                chunk_id=f"web_{i}",
                score=1.0,
            )
            for i, r in enumerate(results.get("results", []))
        ]

        return {
            "relevant_chunks": synthetic_chunks,
            "web_search_results": results.get("results", []),
            "fallback_used": True,
        }
    except Exception as e:
        return {
            "answer": f"Web search failed: {e}",
            "citations": [],
            "fallback_used": True,
        }


# Routing helpers (used as conditional edge functions in the graph)

def route_after_grading(state: GraphState) -> str:
    """Decide what to do after document grading.

    Returns:
        "generate"        – relevant docs found, proceed to generation
        "rewrite_query"   – no relevant docs, still have retries left
        "web_fallback"    – no relevant docs, retries exhausted, try web search
        "give_up"         – no relevant docs, retries exhausted, no web search
    """
    relevant = state.get("relevant_chunks", [])
    retries = state.get("retry_count", 0)

    if relevant:
        return "generate"

    if retries < settings.max_retries:
        return "rewrite_query"

    if settings.use_tavily:
        return "web_fallback"

    return "give_up"


def increment_retry(state: GraphState) -> Dict[str, Any]:
    """Increment the retry counter before looping back to query analysis."""
    return {"retry_count": state.get("retry_count", 0) + 1}


def give_up(state: GraphState) -> Dict[str, Any]:
    """Terminal node when no relevant context is available."""
    return {
        "answer": (
            "I couldn't find relevant information in the documentation to answer your question. "
            "Please try rephrasing, or check if the relevant documentation has been ingested."
        ),
        "citations": [],
    }
