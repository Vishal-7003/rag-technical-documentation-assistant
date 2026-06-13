"""
app/ingestion.py

Loads documents from:
  - local files (.md, .txt, .html)
  - URLs (fetches HTML, strips tags)

Then delegates to VectorStore.ingest() for chunking + embedding.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

import requests
from bs4 import BeautifulSoup

from app.config import settings
from app.vector_store import get_store


# Loaders 

def load_file(path: str) -> tuple[str, str]:
    """Return (text, source_name) for a local file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {path}")

    text = p.read_text(encoding="utf-8", errors="replace")

    if p.suffix.lower() == ".html":
        soup = BeautifulSoup(text, "html.parser")
        # Remove script / style noise
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        text = soup.get_text(separator="\n", strip=True)

    return text, p.name


def load_url(url: str, timeout: int = 15) -> tuple[str, str]:
    """Fetch a URL and return (cleaned_text, url)."""
    headers = {"User-Agent": "RAGDocumentBot/1.0"}
    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()

    content_type = resp.headers.get("content-type", "")
    if "html" in content_type:
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "aside"]):
            tag.decompose()
        text = soup.get_text(separator="\n", strip=True)
    else:
        text = resp.text

    return text, url


# Public ingestion function 

def ingest_corpus(corpus_dir: Optional[str] = None) -> dict:
    """Ingest all files in *corpus_dir* into the vector store.

    Returns a summary dict with counts per source.
    """
    corpus_dir = corpus_dir or settings.corpus_dir
    store = get_store()
    results = {}

    for fname in os.listdir(corpus_dir):
        fpath = os.path.join(corpus_dir, fname)
        if not os.path.isfile(fpath):
            continue
        try:
            text, source = load_file(fpath)
            n = store.ingest(text, source)
            results[source] = {"status": "ok", "chunks": n}
            print(f"  ✓  {source}  →  {n} chunks")
        except Exception as e:
            results[fname] = {"status": "error", "error": str(e)}
            print(f"  ✗  {fname}  →  {e}")

    return results


def ingest_file(path: str) -> dict:
    """Ingest a single local file."""
    store = get_store()
    text, source = load_file(path)
    n = store.ingest(text, source)
    return {"source": source, "chunks": n}


def ingest_url(url: str) -> dict:
    """Fetch a URL and ingest its content."""
    store = get_store()
    text, source = load_url(url)
    n = store.ingest(text, source)
    return {"source": source, "chunks": n}
