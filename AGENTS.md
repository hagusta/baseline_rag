# AGENTS.md

## Build/Test Commands

| Command | Description |
|---------|-------------|
| `make install` | Install dependencies |
| `make ingest` | Chunk JSON → embed → load to Qdrant |
| `make dev` | Run Chainlit app (port 7860) |
| `make eval` | Run RAGAs evaluation (10 questions) |
| `python eval/eval_ragas.py --limit N` | Run evaluation with N questions |

## Prerequisites

- Qdrant running at `http://localhost:6333`
- LLM (granite-4.0-micro) at `http://localhost:8081/v1`
- Data symlink: `data/staging/json/data.json` → `datasets/webcomplexquestions/web_snippets_dev.json`

## Architecture

- `config.yaml` - All configuration (LLM, embedding, Qdrant, chunking)
- `app/` - Core modules (config, embedding, retriever, llm, chainlit_app)
- `scripts/ingest.py` - Data ingestion pipeline
- `eval/eval_ragas.py` - Evaluation script

## How to Investigate

Read highest-value sources first:
- `README*`, root manifests, workspace config, lockfiles
- build, test, lint, formatter, typecheck, codegen config
- CI workflows, pre-commit/task runner config
- Existing instruction files (`AGENTS.md`, `CLAUDE.md`, `.cursor/rules/`, `.cursorrules`)

Prefer executable sources of truth over prose.

## Writing Rules

Include only high-signal, repo-specific guidance:
- Exact commands and shortcuts an agent would guess wrong
- Architecture notes not obvious from filenames
- Framework/toolchain quirks, setup requirements
- References to existing instruction sources

Exclude:
- Generic software advice
- Long tutorials or exhaustive file trees
- Obvious language conventions
- Speculative claims

Keep sections short. Update this file when adding code.