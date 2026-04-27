#!/usr/bin/env python3
import sys
from pathlib import Path

from qdrant_client import QdrantClient

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config import get_config
from app.logging_config import setup_logging, get_logger

setup_logging()
logger = get_logger(__name__)


def check_vector_count():
    config = get_config()

    logger.info(f"Connecting to Qdrant at: {config.qdrant.url}")
    client = QdrantClient(url=config.qdrant.url)

    collections = client.get_collections().collections
    collection_names = [c.name for c in collections]

    if config.qdrant.collection not in collection_names:
        logger.warning(f"Collection '{config.qdrant.collection}' not found")
        logger.info(f"Available collections: {collection_names}")
        return

    info = client.get_collection(collection_name=config.qdrant.collection)
    count = info.points_count
    logger.info(f"Collection '{config.qdrant.collection}' has {count} points")


if __name__ == "__main__":
    check_vector_count()