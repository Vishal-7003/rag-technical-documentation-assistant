"""
app/llm.py

Factory functions that return LangChain-compatible LLM and embedding objects.
Swap provider by changing .env no code changes needed.
"""

from __future__ import annotations

from functools import lru_cache

from app.config import settings


@lru_cache(maxsize=1)
def get_llm():
    """Return a ChatGroq or ChatOpenAI instance based on env config."""
    if settings.llm_provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(
            model=settings.llm_model,
            temperature=0,
            api_key=settings.groq_api_key,
        )
    else:
        from langchain_openai import ChatOpenAI  # type: ignore
        return ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0,
            api_key=settings.openai_api_key,
        )


@lru_cache(maxsize=1)
def get_embeddings():
    """Return a HuggingFace sentence-transformer embedding model.
    
    Using a local model means zero embedding cost and no network dependency
    after first download (~90 MB for all-MiniLM-L6-v2).
    """
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name=settings.embed_model)
