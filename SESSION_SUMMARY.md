# Baseline RAG - Session Summary

## Date: 2026-04-24

This document summarizes all work done in the development session.

---

## 1. Initial Setup & Logging

### Changes Made
- **app/logging_config.py** - Created logging setup with configurable level
- **config.yaml** - Added logging configuration with file rotation
- **app/config.py** - Added LoggingConfig and LoggingFileConfig models

### Configuration
```yaml
logging:
  level: "DEBUG"
  format: "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
  file:
    enabled: true
    path: "logs/app.log"
    max_bytes: 10485760
    backup_count: 5
```

---

## 2. Streaming Ingest with ijson

### Problem
- Large JSON file (606MB) was being loaded entirely into memory
- Solution: Use ijson for streaming processing

### Changes
- **requirements.txt** - Added ijson>=3.2.0
- **scripts/ingest.py** - Complete rewrite to streaming architecture

### Configuration (config.yaml)
```yaml
chunking:
  max_chars: 300
  batch_size: 500
  progress_every_n_batches: 10
```

### Flow
```
JSON file (ijson streaming)
    ↓
batch_size snippets
    ↓
chunk_text() → embedder.embed() → Qdrant upsert()
    ↓
repeat until done
```

---

## 3. Utility Scripts

### Created
- **scripts/check_vector_count.py** - Check vector count in Qdrant
- **scripts/check_llm_api.py** - Test LLM API availability

### Usage
```bash
make check-vectors
make check-llm
```

---

## 4. Security - API Key Management

### Problem
- Hardcoded API keys in config.yaml and app/config.py

### Solution
- Use environment variable `LLM_API_KEY`
- Config.yaml has empty placeholder
- Created .env.example template

### Files Modified
- **config.yaml** - api_key: ""
- **app/config.py** - api_key from os.getenv("LLM_API_KEY", "")
- **.env.example** - Created template

---

## 5. LLM Token & Cost Tracking

### Created
- **app/llm_tracker.py** - Token and cost tracking module

### Features
- Per-call logging: `INFO - LLM: 100 in / 50 out = 150 tokens, $0.000000`
- Summary logging: `INFO - LLM Summary: 10 requests, 1500 tokens, $0.000000`
- Configuration: `llm.price_per_token: 0.0`

---

## 6. Retrieval Metrics Evaluation

### Metrics Implemented
| Metric | Formula |
|--------|---------|
| Recall@K | relevant_retrieved / total_relevant |
| Precision@K | relevant_retrieved / K |
| F1@K | 2×P×R / (P+R) |
| MRR@K | (1/K) × Σ(1/rank_i) |
| Hit@K | 1 if any hit in top K, else 0 |

### Files Created
- **eval/retrieval_metrics.py** - Metrics calculations
- **eval/eval_retrieval.py** - Standalone evaluation script

### Configuration
```yaml
retrieval:
  k_values: [3]
  track_details: true
  details_file: "logs/retrieval_details.json"
```

### Output
- **logs/retrieval_metrics.log** - Table format with | delimiter
- **logs/retrieval_details.json** - Detailed per-question results

### Key Fix - Evaluation Logic
- Changed from matching by (question_id + title) to just question_id
- Relevance: retrieved payload.question_id == CWQ ID

---

## 7. H@K Metric & Order Preservation

### Problem
- Needed to track hit rate and maintain snippet order

### Solution
- Added snippet_index and chunk_index to ingest payload

### Files Modified
- **scripts/ingest.py** - Added snippet_index and chunk_index to payload
- **eval/retrieval_metrics.py** - Added hit_at_k() function
- **eval/eval_retrieval.py** - Added Hit@K to output

---

## 8. Random Selection Evaluation

### Purpose
- Select N random questions from eval set
- Select M random questions from source (not in eval)
- Re-ingest with N+M questions
- Evaluate on N questions only

### Files Created
- **eval/eval_random.py** - Random selection evaluation script
- **Makefile** - Added eval-random targets

### Options
```bash
make eval-random                      # Default: N=10, M=100
python eval/eval_random.py --rerun    # Re-run same selection
python eval/eval_random.py --new      # Fresh selection
```

### Configuration
```yaml
eval_random:
  n_questions: 10
  m_questions: 100
  seed: 42
  cache_dir: "eval/run"
```

---

## 9. All Commands Summary

```bash
# Installation
make install                    # Install dependencies

# Ingestion
make ingest                    # Stream → chunk → embed → load to Qdrant
python scripts/ingest.py --limit N  # Limit chunks

# Utility
make check-vectors            # Check vector count
make check-llm                # Test LLM API

# Evaluation
make eval-retrieval           # Full retrieval metrics
python eval/eval_retrieval.py - Full retrieval metrics

# Chat
make dev                      # Run Chainlit app
```

---

## 10. Files Summary

| File | Description |
|------|-------------|
| scripts/ingest.py | Streaming data ingestion |
| scripts/check_vector_count.py | Check DB count |
| scripts/check_llm_api.py | Test LLM API |
| app/config.py | Configuration models |
| app/embedding.py | Embedding service |
| app/retriever.py | Vector search |
| app/llm.py | LLM client |
| app/llm_tracker.py | Token/cost tracking |
| app/logging_config.py | Logging setup |
| app/chainlit_app.py | Chat UI |
| eval/retrieval_metrics.py | Metrics calculations |
| eval/eval_retrieval.py | Retrieval evaluation |
| eval/eval_random.py | Random selection eval |
| config.yaml | Main configuration |
| Makefile | Build commands |
| AGENTS.md | Development guide |
| README.md | Project documentation |
| .env.example | Environment template |

---

## Notes

- All scripts use logging at INFO level for key operations
- File logging enabled by default with rotation
- API keys stored in environment variables, not in config
- Evaluation tracks question_id and retrieved IDs for analysis
- Random selection evaluation caches selections for reproducibility