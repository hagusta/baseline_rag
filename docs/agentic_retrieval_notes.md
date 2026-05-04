# Agentic Retrieval - Project Notes

## NER Alternatives

| Approach | Pros | Cons | Size | Status |
|----------|------|------|------|--------|
| **spaCy** | Accurate, pre-trained models, built-in NER | Heavy (~50MB+ model), slow init | ~150MB | Future alternative |
| **NLTK + Punkt** | Already in requirements.txt, lightweight | No built-in NER, needs rules/patterns | ~5MB | Not implemented |
| **Regex + keyword matching** | Zero dependencies, fast | Low accuracy, needs maintenance | 0MB | Not implemented |
| **LLM-based extraction** | Flexible, uses existing LLM | Costs tokens, slower, needs structured output | 0MB | Default (current) |

### Decision
Default to LLM-based entity extraction using LangChain's `with_structured_output()` with Pydantic validation. spaCy noted as future alternative if performance/cost becomes an issue.

## Architecture

```
AgenticRetriever
    ↓
┌─────────────────────────────────────┐
│  Phase 1: PLAN (extract entities,   │
│              construct query,       │
│              update KG,             │
│              find knowledge gap)    │
│         ↓                           │
│  Phase 2: RETRIEVE (top K search,   │
│                    no reranker)     │
│         ↓                           │
│  Phase 3: VALIDATE (judge relevancy,│
│                     filter contexts)│
│         ↓                           │
│  Loop until gap empty or N iters    │
└─────────────────────────────────────┘
```

## Design Decisions

1. **Single agent** - Simpler than 3 agents, easier to debug
2. **LangChain structured output** - Native Pydantic validation prevents hallucinations
3. **Knowledge graph edges as tuples** - (source, target, relation)
4. **Use existing `rerank=False`** - No changes needed to retriever
5. **Separate LLM for agent** - Independent from main RAG LLM
