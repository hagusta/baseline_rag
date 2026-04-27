# Baseline RAG

A streaming RAG pipeline with pluggable storage backends and Chainlit chat UI.

## Features

- Streaming data ingestion with ijson (handles large JSON files efficiently)
- Pluggable storage backends (dense/sparse can use different providers)
- Sentence-transformers embedding (all-MiniLM-L6-v2)
- Hybrid search (dense + sparse with RRF)
- Qdrant vector database (configurable)
- Chainlit chat interface
- Configurable via `config.yaml`

## Quick Start

```bash
# Install dependencies
make install

# Ingest data to storage
make ingest

# Run chat UI
make dev
```

## Commands

| Command | Description |
|---------|-------------|
| `make install` | Install dependencies |
| `make ingest` | Stream → chunk → embed → load to storage |
| `make check-vectors` | Check vector count in storage |
| `make check-llm` | Test LLM API availability |
| `make dev` | Run Chainlit app (port 7860) |
| `make eval` | Run RAGAs evaluation (10 questions) |
| `make eval-retrieval` | Run retrieval metrics on all questions |
| `make eval-random` | Random eval (10 questions, 100 source) |

## Manual Eval Commands

```bash
# RAGAs evaluation
python eval/eval_ragas.py
python eval/eval_ragas.py --limit 10

# Retrieval metrics
python eval/eval_retrieval.py
python eval/eval_retrieval.py --limit N

# Random selection evaluation
python eval/eval_random.py               # Default: 10 questions, 100 source
python eval/eval_random.py --n 5 --m 50 # Custom N and M
python eval/eval_random.py --rerun       # Re-run same selection
python eval/eval_random.py --new        # Fresh random selection
```

## Configuration

Edit `config.yaml`:

| Section | Key | Description |
|---------|-----|-------------|
| `storage.dense` | `provider` | Storage provider for dense (qdrant) |
| `storage.dense` | `url` | Dense storage URL |
| `storage.dense` | `collection` | Dense collection name |
| `storage.sparse` | `provider` | Storage provider for sparse (qdrant) |
| `storage.sparse` | `url` | Sparse storage URL |
| `storage.sparse` | `collection` | Sparse collection name |
| `chunking` | `batch_size` | Snippets per batch (default: 500) |
| `chunking` | `max_chars` | Max chars per chunk (default: 300) |
| `chunking` | `progress_every_n_batches` | Log interval (default: 10) |
| `qdrant` | `url` | Qdrant server URL |
| `qdrant` | `collection` | Collection name |
| `embedding` | `model` | Embedding model |

## Pluggable Storage

Dense and sparse search can use different storage backends:

```yaml
storage:
  dense:
    provider: "qdrant"           # qdrant, pinecone, weaviate...
    url: "http://localhost:6333"
    collection: "baseline_rag"
  sparse:
    provider: "qdrant"           # qdrant, elasticsearch, solr...
    url: "http://localhost:6333"
    collection: "baseline_rag"
```

## Architecture

```
JSON file (ijson streaming)
    ↓
batch_size snippets
    ↓
chunk_text() → embedder.embed() → StorageBackend.upsert()
    ↓
repeat until done

Retrieval:
Query → Retriever → StorageBackend (pluggable)
                  ↓
        dense_search() / sparse_search() / hybrid_search()
```

## Requirements

- Python 3.12+
- Qdrant (running at configured URL)
- Data symlink: `data/staging/json/data.json`

## Files

```
.
├── app/
│   ├── config.py            # Configuration models
│   ├── embedding.py         # Embedding service
│   ├── retriever.py       # Vector search
│   ├── storage_backend.py # Storage abstraction layer
│   ├── llm.py           # LLM client
│   ├── logging_config.py  # Logging setup
│   └── chainlit_app.py   # Chat UI
├── scripts/
│   ├── ingest.py           # Streaming ingestion
│   ├── check_vector_count.py
│   └── check_llm_api.py
├── eval/
│   ├── eval_ragas.py      # RAGAs evaluation
│   ├── eval_retrieval.py # Retrieval metrics
│   └── eval_random.py    # Random selection eval
├── config.yaml
├── requirements.txt
└── Makefile
```