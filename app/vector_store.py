"""
app/vector_store.py
-------------------
Thin wrapper around ChromaDB that exposes:
  - ingest(docs)  → chunk, embed, store
  - search(query) → List[DocumentChunk]
  - list_sources() → List[str]
  - delete(source) → removes all chunks from a source
"""

from __future__ import annotations

import hashlib
import os
from typing import List

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings
from app.llm import get_embeddings
from app.state import DocumentChunk


# ── Splitter config ───────────────────────────────────────────────────────────
# RecursiveCharacterTextSplitter tries to split on paragraph → sentence →
# word boundaries in order, which preserves semantic coherence better than
# fixed-size splits – important for technical prose with code blocks.

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=settings.chunk_size,
    chunk_overlap=settings.chunk_overlap,
    separators=["\n\n", "\n", " ", ""],   # prefer paragraph breaks first
)


def _make_chunk_id(source: str, idx: int) -> str:
    h = hashlib.md5(source.encode()).hexdigest()[:8]
    return f"{h}_{idx}"


class VectorStore:
    def __init__(self):
        os.makedirs(settings.chroma_persist_dir, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=settings.chroma_persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=settings.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._embed = get_embeddings()

    # Public API 

    def ingest(self, text: str, source: str) -> int:
        """Chunk *text*, embed, and upsert into ChromaDB.

        Returns the number of chunks added.
        """
        chunks = _splitter.split_text(text)
        if not chunks:
            return 0

        ids = [_make_chunk_id(source, i) for i in range(len(chunks))]
        embeddings = self._embed.embed_documents(chunks)

        self._collection.upsert(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=[{"source": source, "chunk_idx": i} for i in range(len(chunks))],
        )
        return len(chunks)

    def search(self, query: str, top_k: int | None = None) -> List[DocumentChunk]:
        """Return top-k most similar chunks for *query*."""
        k = top_k or settings.top_k
        n_total = self._collection.count()
        if n_total == 0:
            return []
        k = min(k, n_total)

        query_vec = self._embed.embed_query(query)
        results = self._collection.query(
            query_embeddings=[query_vec],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

        chunks: List[DocumentChunk] = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            chunks.append(
                DocumentChunk(
                    content=doc,
                    source=meta.get("source", "unknown"),
                    chunk_id=f"{meta.get('source','')}_{meta.get('chunk_idx',0)}",
                    score=round(1 - dist, 4),   # convert distance → similarity
                )
            )
        return chunks

    def list_sources(self) -> List[str]:
        """Return sorted list of unique source names in the collection."""
        total = self._collection.count()
        if total == 0:
            return []
        all_meta = self._collection.get(include=["metadatas"])["metadatas"]
        return sorted({m.get("source", "unknown") for m in all_meta})

    def delete_source(self, source: str) -> int:
        """Delete all chunks belonging to *source*. Returns chunks removed."""
        results = self._collection.get(
            where={"source": source},
            include=["metadatas"],
        )
        ids = results.get("ids", [])
        if ids:
            self._collection.delete(ids=ids)
        return len(ids)

    def count(self) -> int:
        return self._collection.count()


# Module-level singleton – shared across all requests
_store: VectorStore | None = None


def get_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore()
    return _store
