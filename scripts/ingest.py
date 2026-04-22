#!/usr/bin/env python3
import json
import sys
from pathlib import Path

import nltk
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config import get_config
from app.embedding import get_embedder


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


def load_snippets(json_path: str, limit: int = 0) -> list[dict]:
    path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {json_path}")

    with open(path) as f:
        data = json.load(f)

    snippets = []
    for item in data:
        if "web_snippets" in item:
            for snippet in item["web_snippets"]:
                snippets.append({
                    "question": item.get("question", ""),
                    "snippet": snippet.get("snippet", ""),
                    "title": snippet.get("title", ""),
                })
                if limit > 0 and len(snippets) >= limit:
                    return snippets
    return snippets


def create_collection(client: QdrantClient, collection_name: str, vector_size: int):
    collections = client.get_collections().collections
    if any(c.name == collection_name for c in collections):
        print(f"Collection '{collection_name}' already exists. Deleting...")
        client.delete_collection(collection_name=collection_name)

    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )
    print(f"Created collection: {collection_name}")


def ingest(limit: int = 0):
    config = get_config()
    embedder = get_embedder()

    print(f"Loading snippets from: {config.data.source_json}")
    snippets = load_snippets(config.data.source_json, limit)
    print(f"Loaded {len(snippets)} snippets")

    print("Chunking texts...")
    chunks = []
    for i, snippet in enumerate(snippets):
        text = snippet["snippet"]
        text_chunks = chunk_text(text, config.chunking.max_chars)
        for chunk in text_chunks:
            chunks.append({
                "text": chunk,
                "question": snippet["question"],
                "title": snippet["title"],
                "source_snippet": text,
            })

    print(f"Created {len(chunks)} chunks")

    print("Embedding chunks...")
    texts = [c["text"] for c in chunks]
    embeddings = embedder.embed(texts)

    print(f"Connecting to Qdrant at: {config.qdrant.url}")
    client = QdrantClient(url=config.qdrant.url)

    create_collection(client, config.qdrant.collection, config.qdrant.vector_size)

    print("Uploading to Qdrant...")
    batch_size = 500
    total = len(chunks)

    for batch_start in range(0, total, batch_size):
        batch_end = min(batch_start + batch_size, total)
        points = []
        for i, (chunk, embedding) in enumerate(zip(chunks[batch_start:batch_end], embeddings[batch_start:batch_end])):
            points.append(
                PointStruct(
                    id=batch_start + i,
                    vector=embedding,
                    payload={
                        "text": chunk["text"],
                        "question": chunk["question"],
                        "title": chunk["title"],
                        "source_snippet": chunk["source_snippet"],
                    },
                )
            )

        client.upsert(
            collection_name=config.qdrant.collection,
            points=points,
        )
        print(f"Uploaded {batch_end}/{total} chunks")

    print(f"Successfully ingested {total} chunks to Qdrant!")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ingest data to Qdrant")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of snippets to process (0 = all)")
    args = parser.parse_args()

    ingest(limit=args.limit)
