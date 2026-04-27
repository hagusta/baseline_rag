#!/usr/bin/env python3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config import get_config
from app.logging_config import setup_logging, get_logger

setup_logging()
logger = get_logger(__name__)


def check_llm_api():
    config = get_config()

    logger.info(f"Checking LLM API: {config.llm.server}")
    logger.info(f"Model: {config.llm.model}")

    from app.llm import get_llm

    llm = get_llm()
    logger.info("Sending test prompt...")

    start_time = time.time()
    try:
        response = llm.complete("Hi")
        elapsed = time.time() - start_time
        logger.info(f"Response received in {elapsed:.2f}s")
        logger.info(f"Response: {response[:100]}...")
    except Exception as e:
        logger.error(f"LLM API error: {e}")


if __name__ == "__main__":
    check_llm_api()