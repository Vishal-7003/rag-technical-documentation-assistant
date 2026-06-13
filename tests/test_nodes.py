"""
tests/test_nodes.py
-------------------
Unit tests for the LangGraph nodes and vector store.

Run with:  pytest tests/ -v
"""

import os
import sys
import pytest

# Add root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

os.environ.setdefault("GROQ_API_KEY", "test-key")
os.environ.setdefault("CHROMA_PERSIST_DIR", "/tmp/test_chroma_db")


# ── Vector store tests ────────────────────────────────────────────────────────

class TestVectorStore:
    def setup_method(self):
        """Use a fresh in-memory store for each test."""
        import chromadb
        from app.vector_store import VectorStore
        from app import vector_store as vs_module
        vs_module._store = None   # reset singleton

    def test_ingest_and_search(self, tmp_path):
        """Ingested text should be retrievable."""
        from app.vector_store import get_store
        store = get_store()

        n = store.ingest(
            "FastAPI is a web framework for building APIs with Python.",
            source="test_doc.md",
        )
        assert n >= 1

        results = store.search("Python web API framework", top_k=1)
        assert len(results) == 1
        assert results[0]["source"] == "test_doc.md"
        assert 0 <= results[0]["score"] <= 1.0

    def test_list_sources(self):
        from app.vector_store import get_store
        store = get_store()
        store.ingest("Some content here", source="doc_a.md")
        store.ingest("Other content", source="doc_b.md")
        sources = store.list_sources()
        assert "doc_a.md" in sources
        assert "doc_b.md" in sources

    def test_delete_source(self):
        from app.vector_store import get_store
        store = get_store()
        store.ingest("Content to delete", source="temporary.md")
        assert "temporary.md" in store.list_sources()
        store.delete_source("temporary.md")
        assert "temporary.md" not in store.list_sources()


# ── State schema tests ────────────────────────────────────────────────────────

class TestGraphState:
    def test_state_fields(self):
        """GraphState should have all required keys."""
        from app.state import GraphState
        required = [
            "query_id", "original_query", "rewritten_query",
            "retrieved_chunks", "relevant_chunks",
            "answer", "citations", "retry_count", "fallback_used",
        ]
        # TypedDict keys are accessible via __annotations__
        annotations = GraphState.__annotations__
        for field in required:
            assert field in annotations, f"Missing field: {field}"


# ── Routing logic tests ───────────────────────────────────────────────────────

class TestRouting:
    def _make_state(self, relevant_chunks, retry_count):
        return {
            "query_id": "test",
            "original_query": "test question",
            "rewritten_query": "test question expanded",
            "retrieved_chunks": [],
            "relevant_chunks": relevant_chunks,
            "grading_notes": "",
            "answer": "",
            "citations": [],
            "hallucination_check": None,
            "retry_count": retry_count,
            "fallback_used": False,
            "web_search_results": [],
            "session_id": None,
            "chat_history": [],
            "error": None,
        }

    def test_route_to_generate_when_relevant_docs(self):
        from app.nodes import route_after_grading
        state = self._make_state(
            relevant_chunks=[{"content": "x", "source": "s", "chunk_id": "c1", "score": 0.9}],
            retry_count=0,
        )
        assert route_after_grading(state) == "generate"

    def test_route_to_rewrite_when_no_docs_and_retries_left(self):
        from app.nodes import route_after_grading
        from unittest.mock import patch
        from app import config
        with patch.object(config.settings, "max_retries", 2):
            state = self._make_state(relevant_chunks=[], retry_count=0)
            assert route_after_grading(state) == "rewrite_query"

    def test_route_to_give_up_when_retries_exhausted(self):
        from app.nodes import route_after_grading
        from unittest.mock import patch
        from app import config
        with patch.object(config.settings, "max_retries", 2), \
             patch.object(config.settings, "tavily_api_key", ""):
            state = self._make_state(relevant_chunks=[], retry_count=2)
            assert route_after_grading(state) == "give_up"

    def test_increment_retry(self):
        from app.nodes import increment_retry
        state = self._make_state(relevant_chunks=[], retry_count=1)
        result = increment_retry(state)
        assert result["retry_count"] == 2
