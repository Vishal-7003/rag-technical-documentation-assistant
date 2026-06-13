#!/usr/bin/env python3
"""
fetch_corpus.py
---------------
Downloads 4 technical documentation pages and saves them to corpus/.
Documents chosen:
  1. FastAPI Introduction  covers routing, request/response models
  2. Pydantic v2 Overview  covers data validation concepts
  3. LangChain Expression Language (LCEL) Overview
  4. ChromaDB Getting Started

Run once before starting the server if you want pre-loaded corpus:
  python fetch_corpus.py
"""

import os
import time
import requests
from bs4 import BeautifulSoup

CORPUS_DIR = "corpus"
os.makedirs(CORPUS_DIR, exist_ok=True)

DOCS = [
    {
        "url": "https://fastapi.tiangolo.com/",
        "filename": "fastapi_intro.md",
        "description": "FastAPI Introduction",
    },
    {
        "url": "https://docs.pydantic.dev/latest/",
        "filename": "pydantic_overview.md",
        "description": "Pydantic v2 Overview",
    },
    {
        "url": "https://python.langchain.com/docs/concepts/lcel/",
        "filename": "langchain_lcel.md",
        "description": "LangChain LCEL Overview",
    },
    {
        "url": "https://docs.trychroma.com/getting-started",
        "filename": "chromadb_getting_started.md",
        "description": "ChromaDB Getting Started",
    },
]

# Fallback: if URLs are inaccessible, write minimal stub files so the system
# can still start and be ingested with real content later via POST /ingest.
STUBS = {
    "fastapi_intro.md": """# FastAPI Introduction

FastAPI is a modern, fast (high-performance) web framework for building APIs with Python based on standard Python type hints.

## Key Features
- **Fast**: Very high performance, on par with NodeJS and Go (thanks to Starlette and Pydantic)
- **Fast to code**: Increase the speed to develop features by about 200% to 300%
- **Fewer bugs**: Reduce about 40% of human (developer) induced errors
- **Intuitive**: Great editor support. Completion everywhere. Less time debugging
- **Easy**: Designed to be easy to use and learn. Less time reading docs
- **Short**: Minimize code duplication. Multiple features from each parameter declaration
- **Robust**: Get production-ready code. With automatic interactive documentation
- **Standards-based**: Based on OpenAPI and JSON Schema

## Installation
```bash
pip install fastapi uvicorn
```

## First Steps
```python
from fastapi import FastAPI

app = FastAPI()

@app.get("/")
async def root():
    return {"message": "Hello World"}
```

## Path Parameters
```python
@app.get("/items/{item_id}")
async def read_item(item_id: int):
    return {"item_id": item_id}
```

## Query Parameters
```python
@app.get("/items/")
async def read_items(skip: int = 0, limit: int = 10):
    return fake_items_db[skip : skip + limit]
```

## Request Body
```python
from pydantic import BaseModel

class Item(BaseModel):
    name: str
    description: str | None = None
    price: float
    tax: float | None = None

@app.post("/items/")
async def create_item(item: Item):
    return item
```
""",
    "pydantic_overview.md": """# Pydantic v2 Overview

Pydantic is the most widely used data validation library for Python. Fast and extensible, Pydantic plays nicely with your linters/IDE/brain.

## Core Concepts

### BaseModel
The primary way to define schemas in Pydantic is via models. Models are classes which inherit from BaseModel and define fields as annotated attributes.

```python
from pydantic import BaseModel, ValidationError

class User(BaseModel):
    id: int
    name: str = 'John Doe'
    signup_ts: datetime | None = None
    friends: list[int] = []

user = User(id='123', signup_ts='2019-06-01 12:22', friends=[1, 2, '3'])
print(user.id)  # 123
```

### Validation
Pydantic validates all data against the types you define. If data cannot be coerced to the specified type, a ValidationError is raised.

### Field Types
Pydantic supports all standard Python types and many special types:
- int, str, float, bool
- list, dict, tuple, set
- datetime, date, UUID
- Optional[X] (equivalent to X | None)
- Union[X, Y]

### Validators
```python
from pydantic import field_validator

class MyModel(BaseModel):
    name: str

    @field_validator('name')
    @classmethod
    def name_must_be_capitalized(cls, v: str) -> str:
        return v.capitalize()
```

## V2 Changes
Pydantic V2 was rewritten in Rust for performance. Key changes:
- ~5-50x faster than V1
- model_validator replaces root_validator
- field_validator replaces validator
- model_config replaces inner Config class
""",
    "langchain_lcel.md": """# LangChain Expression Language (LCEL)

LCEL (LangChain Expression Language) is a declarative way to compose chains of LangChain components.

## Why LCEL?
- First-class streaming support
- Async support out of the box
- Optimized parallel execution
- Retries and fallbacks
- Access to intermediate results
- Input and output schemas

## Basic Usage
```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

prompt = ChatPromptTemplate.from_template("tell me a joke about {topic}")
model = ChatOpenAI()

chain = prompt | model

result = chain.invoke({"topic": "ice cream"})
```

## The Pipe Operator
The | operator composes two Runnables into a sequence. It creates a RunnableSequence.

## Runnable Interface
All components in LCEL implement the Runnable interface:
- invoke: Call with single input, return single output
- batch: Call with list of inputs, return list of outputs
- stream: Call with single input, yield output chunks
- ainvoke, abatch, astream: Async variants

## RAG Example
```python
from langchain_core.runnables import RunnablePassthrough

def format_docs(docs):
    return "\\n\\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

rag_chain.invoke("What is Task Decomposition?")
```

## Streaming
```python
for chunk in chain.stream({"topic": "parrot"}):
    print(chunk.content, end="", flush=True)
```
""",
    "chromadb_getting_started.md": """# ChromaDB Getting Started

Chroma is the open-source embedding database. It makes it easy to build LLM apps by making knowledge, facts, and skills pluggable for LLMs.

## Installation
```bash
pip install chromadb
```

## Basic Usage

### Running Chroma
```python
import chromadb
client = chromadb.Client()
```

For persistent storage:
```python
client = chromadb.PersistentClient(path="/path/to/save/to")
```

### Creating Collections
```python
collection = client.create_collection(name="my_collection")
```

### Adding Documents
```python
collection.add(
    documents=["This is a document", "This is another document"],
    metadatas=[{"source": "my_source"}, {"source": "my_source"}],
    ids=["id1", "id2"]
)
```

### Querying
```python
results = collection.query(
    query_texts=["This is a query document"],
    n_results=2
)
```

### Embedding Functions
Chroma supports multiple embedding functions:
- Default: all-MiniLM-L6-v2 (sentence-transformers)
- OpenAI Embeddings
- Cohere Embeddings
- Hugging Face Embeddings

```python
from chromadb.utils import embedding_functions

openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key="YOUR_API_KEY",
    model_name="text-embedding-3-small"
)

collection = client.create_collection(
    name="my_collection",
    embedding_function=openai_ef
)
```

## Metadata Filtering
```python
collection.query(
    query_texts=["document"],
    n_results=2,
    where={"source": "my_source"},
    where_document={"$contains": "word"}
)
```

## Collections
- get_or_create_collection: Create or get existing
- list_collections: List all collections
- delete_collection: Remove a collection
- collection.count(): Number of embeddings
- collection.peek(): Preview first 10 items
"""
}


def fetch_and_clean(url: str, timeout: int = 20) -> str:
    """Download URL, strip HTML tags, return clean text."""
    headers = {"User-Agent": "RAGCorpusFetcher/1.0"}
    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "aside"]):
        tag.decompose()
    return soup.get_text(separator="\n", strip=True)


def main():
    print("Fetching corpus documents...\n")
    for doc in DOCS:
        out_path = os.path.join(CORPUS_DIR, doc["filename"])
        if os.path.exists(out_path):
            print(f"  [skip] {doc['filename']} already exists")
            continue

        print(f"  Fetching {doc['description']}...")
        try:
            text = fetch_and_clean(doc["url"])
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(f"# Source: {doc['url']}\n\n{text}")
            print(f"    ✓ saved to {out_path}")
        except Exception as e:
            print(f"    ✗ failed ({e}) – writing stub instead")
            stub = STUBS.get(doc["filename"], f"# {doc['description']}\n\nContent unavailable.")
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(stub)

        time.sleep(1)  # be polite

    print(f"\nCorpus ready: {len(os.listdir(CORPUS_DIR))} files in ./{CORPUS_DIR}/")


if __name__ == "__main__":
    main()
