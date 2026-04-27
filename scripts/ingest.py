#!/usr/bin/env python3
import logging
import sys
import time
from pathlib import Path

import ijson
import nltk

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config import get_config
from app.embedding import get_embedder
from app.logging_config import setup_logging, get_logger
from app.storage_backend import StorageBackend, StorageConfig, create_storage_backend

setup_logging()
logger = get_logger(__name__)


def ensure_sentencizer():
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)


def chunk_text(text: str, max_chars: int = 300) -> list[str]:
    ensure_sentencizer()
    sentences = nltk.sent_tokenize(text)

    chunks = []
    current_chunk = ""

    for sentence in sentences:
        if len(current_chunk) + len(sentence) + 1 <= max_chars:
            current_chunk += " " + sentence if current_chunk else sentence
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            if len(sentence) <= max_chars:
                current_chunk = sentence
            else:
                words = sentence.split()
                current_chunk = ""
                for word in words:
                    if len(current_chunk) + len(word) + 1 <= max_chars:
                        current_chunk += " " + word if current_chunk else word
                    else:
                        if current_chunk:
                            chunks.append(current_chunk.strip())
                        current_chunk = word

    if current_chunk:
        chunks.append(current_chunk.strip())

    return chunks


def stream_snippets(json_path: str, batch_size: int, progress_every_n: int):
    """Stream snippets from JSON file using ijson, yielding batches."""
    path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {json_path}")

    with open(path, 'rb') as f:
        batch = []
        batch_num = 0
        for item in ijson.items(f, 'item'):
            if 'web_snippets' in item:
                question = item.get("question", "")
                question_id = item.get("question_ID", "")
                for snippet_index, snippet in enumerate(item['web_snippets']):
                    batch.append({
                        "question": question,
                        "question_id": question_id,
                        "snippet": snippet.get("snippet", ""),
                        "title": snippet.get("title", ""),
                        "snippet_index": snippet_index,
                    })
                    if len(batch) >= batch_size:
                        yield batch, batch_num
                        batch_num += 1
                        batch = []

        if batch:
            yield batch, batch_num


def process_batch(storage: StorageBackend, collection_name: str, snippet_batch: list, max_chars: int, id_offset: int, vector_name: str = "dense"):
    """Process a batch: chunk -> embed -> upload."""
    chunks = []
    for snippet in snippet_batch:
        text = snippet["snippet"]
        text_chunks = chunk_text(text, max_chars)
        snippet_index = snippet.get("snippet_index", 0)
        for chunk_index, chunk in enumerate(text_chunks):
            chunks.append({
                "text": f"## {snippet.get('title', '')}\n\n{chunk}",
                "question": snippet["question"],
                "question_id": snippet.get("question_id", ""),
                "title": snippet["title"],
                "source_snippet": text,
                "snippet_index": snippet_index,
                "chunk_index": chunk_index,
            })

    if not chunks:
        return 0

    texts = [c["text"] for c in chunks]
    embedder = get_embedder()
    embeddings = embedder.embed(texts)

    points = []
    for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        points.append({
            "id": id_offset + i,
            "vector": {vector_name: embedding},
            "payload": {
                "text": chunk["text"],
                "question": chunk["question"],
                "question_id": chunk.get("question_id", ""),
                "title": chunk["title"],
                "source_snippet": chunk["source_snippet"],
                "snippet_index": chunk.get("snippet_index", 0),
                "chunk_index": chunk.get("chunk_index", 0),
            },
        })

    storage.upsert(collection_name=collection_name, points=points)
    return len(chunks)


def ingest(limit: int = 0, source: str | None = None):
    config = get_config()
    embedder = get_embedder()

    source_json = source or config.data.source_json
    logger.info(f"Loading snippets from: {source_json}")
    logger.info(f"Batch size: {config.chunking.batch_size}")

    dense_config = StorageConfig(
        provider=config.storage.dense.provider,
        url=config.storage.dense.url,
        collection=config.storage.dense.collection,
        vector_size=config.storage.dense.vector_size,
    )
    storage = create_storage_backend(dense_config)

    vector_name = config.hybrid_search.dense_vector_name  # Always "dense"
    sparse_vector_name = config.hybrid_search.sparse_vector_name  # Always "sparse" - always create both

    storage.create_collection(
        config.qdrant.collection,
        config.qdrant.vector_size,
        dense_vector_name=vector_name,
        sparse_vector_name=sparse_vector_name,
    )

    total_chunks = 0
    batch_num = 0
    id_offset = 0

    start_time = time.time()
    for snippet_batch, bn in stream_snippets(
        source_json,
        config.chunking.batch_size,
        config.chunking.progress_every_n_batches
    ):
        num_chunks = process_batch(
            storage,
            config.qdrant.collection,
            snippet_batch,
            config.chunking.max_chars,
            id_offset,
            vector_name
        )

        total_chunks += num_chunks
        id_offset += num_chunks
        batch_num = bn + 1

        if (batch_num) % config.chunking.progress_every_n_batches == 0:
            elapsed = time.time() - start_time
            logger.info(f"Processed {batch_num} batches, {total_chunks} chunks in {elapsed:.2f}s")

        if limit > 0 and total_chunks >= limit:
            logger.info(f"Reached limit: {limit} chunks")
            break

    elapsed = time.time() - start_time
    logger.info(f"Successfully ingested {total_chunks} chunks in {batch_num} batches ({elapsed:.2f}s)")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ingest data to storage")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of chunks to process (0 = all)")
    parser.add_argument("--source", type=str, default=None, help="Source JSON file (overrides config)")
    args = parser.parse_args()

    ingest(limit=args.limit, source=args.source)