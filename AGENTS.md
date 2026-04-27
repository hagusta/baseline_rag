# AGENTS.md

## Build/Test Commands

| Command | Description |
|---------|-------------|
| `make install` | Install dependencies |
| `make ingest` | Stream → chunk → embed → load to Qdrant |
| `make check-vectors` | Check vector count in Qdrant |
| `make check-llm` | Test LLM API availability |
| `make dev` | Run Chainlit app (port 7860) |
| `make eval` | Run RAGAs evaluation (10 questions) |

## Ingest Options

```bash
python scripts/ingest.py --limit N  # Limit total chunks (0 = all)
```

## Retrieval Evaluation

```bash
make eval-retrieval                  # Run on all questions
python eval/eval_retrieval.py --limit N  # Limit to N questions
```

## Random Selection Evaluation

Select N random questions from eval set + M random from source (not in eval).

```bash
make eval-random                    # Default: N=10, M=100
python eval/eval_random.py --n 5 --m 50  # Custom N and M
python eval/eval_random.py --rerun        # Re-run same selection
python eval/eval_random.py --new          # Fresh random selection
```

## Config

Edit `config.yaml` for:
- `storage.dense.provider` - Storage provider for dense (qdrant, pinecone, weaviate...)
- `storage.dense.url` - Dense storage URL
- `storage.dense.collection` - Dense collection name
- `storage.sparse.provider` - Storage provider for sparse (qdrant, elasticsearch, solr...)
- `storage.sparse.url` - Sparse storage URL
- `storage.sparse.collection` - Sparse collection name
- `qdrant.collection` - Collection name (legacy)
- `qdrant.url` - Qdrant server URL (legacy)
- `chunking.batch_size` - Snippets per batch (default: 500)
- `chunking.progress_every_n_batches` - Progress log interval (default: 10)
- `embedding.model` - Embedding model
- `logging.level` - DEBUG, INFO, WARNING, ERROR
- `logging.file.enabled` - Enable file logging (default: true)
- `logging.file.path` - Log file path (default: logs/app.log)
- `logging.file.max_bytes` - Max file size before rotation (default: 10485760)
- `logging.file.backup_count` - Number of backup files (default: 5)
- `retrieval.k_values` - K values for metrics (default: [3])
- `retrieval.track_details` - Track question_id and retrieved IDs (default: true)
- `retrieval.details_file` - Output file for details (default: logs/retrieval_details.json)

### Pluggable Storage Backend

```yaml
storage:
  dense:
    provider: "qdrant"           # qdrant, pinecone, weaviate...
    url: "http://localhost:6333"
    collection: "baseline_rag"
    vector_size: 384
    dense_vector_name: "dense"
  sparse:
    provider: "qdrant"           # qdrant, elasticsearch, solr...
    url: "http://localhost:6333"
    collection: "baseline_rag"
    sparse_vector_name: "sparse"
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
```

## Storage Architecture

Dense and sparse can use different backends (configured via `config.yaml`):

```
Query → Retriever → StorageBackend (abstract)
                  ↓
         ┌────────┴────────┐
         ↓                 ↓
  DenseStorage      SparseStorage
  (Qdrant,        (Qdrant,
   Pinecone,        Elasticsearch,
   Weaviate...)     Solr...)
```

## Prerequisites

- Qdrant running at `http://localhost:6333`
- LLM at `config.llm.server`
- Data symlink: `data/staging/json/data.json`

## API Key Security

API keys are stored in environment variables, NOT in config files.

**Required env var:** `LLM_API_KEY`

**Setup:**
```bash
# Copy template
cp .env.example .env

# Edit with your key
nano .env

# Export for current session
export $(cat .env | xargs)
```

**Security rules:**
- Never commit actual API keys to Git
- config.yaml has empty placeholder for api_key
- .env is in .gitignore

## Scripts

- `scripts/ingest.py` - Streaming data ingestion pipeline
- `scripts/check_vector_count.py` - Check vector DB count
- `scripts/check_llm_api.py` - Test LLM API
- `eval/eval_ragas.py` - Evaluation script

## Modules

- `app/config.py` - Configuration models
- `app/embedding.py` - Embedding service
- `app/retriever.py` - Vector search
- `app/storage_backend.py` - Storage abstraction layer
- `app/sparse_encoder.py` - Sparse encoding (BM25-style)
- `app/llm.py` - LLM client
- `app/llm_tracker.py` - LLM token and cost tracking
- `app/logging_config.py` - Logging setup
- `app/chainlit_app.py` - Chat UI

## LLM Token Tracking

LLM usage is tracked per-instance at INFO log level.

**Per-call logging:**
```
INFO - LLM: 100 in / 50 out = 150 tokens, $0.000000
```

**Summary (logged on exit or log_usage() call):**
```
INFO - LLM Summary: 10 requests, 1500 tokens, $0.000000
```

**Price configuration (placeholder):**
```yaml
llm:
  price_per_token: 0.0  # Set actual cost per token
```

## Writing Rules

- Use existing libraries before adding new ones
- Follow existing code style
- No hardcoded values - use config.yaml
- Include logging for all scripts