"""
app/config.py

Central config reads from environment / .env file.
"""

from __future__ import annotations

import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    # LLM
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    llm_model: str = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")

    # Embeddings
    embed_model: str = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")

    # Vector store
    chroma_persist_dir: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    collection_name: str = "tech_docs"

    # Corpus
    corpus_dir: str = os.getenv("CORPUS_DIR", "./corpus")

    # RAG params
    top_k: int = int(os.getenv("TOP_K", "5"))
    max_retries: int = int(os.getenv("MAX_RETRIES", "2"))
    chunk_size: int = 800
    chunk_overlap: int = 100

    # Optional integrations
    tavily_api_key: str = os.getenv("TAVILY_API_KEY", "")

    @property
    def use_tavily(self) -> bool:
        return bool(self.tavily_api_key)

    @property
    def llm_provider(self) -> str:
        if self.groq_api_key:
            return "groq"
        if self.openai_api_key:
            return "openai"
        raise ValueError(
            "No LLM API key found. Set GROQ_API_KEY or OPENAI_API_KEY in .env"
        )


settings = Settings()
