# ChromaDB Getting Started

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
