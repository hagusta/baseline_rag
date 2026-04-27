import logging
import sys
from pathlib import Path
from logging.handlers import RotatingFileHandler

from app.config import get_config


def setup_logging():
    config = get_config()

    logging.basicConfig(
        level=getattr(logging, config.logging.level.upper(), logging.DEBUG),
        format=config.logging.format,
    )

    root_logger = logging.getLogger()
    root_logger.handlers.clear()

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(logging.Formatter(config.logging.format))
    root_logger.addHandler(console_handler)

    if config.logging.file.enabled:
        log_path = Path(config.logging.file.path)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = RotatingFileHandler(
            filename=config.logging.file.path,
            maxBytes=config.logging.file.max_bytes,
            backupCount=config.logging.file.backup_count,
        )
        file_handler.setFormatter(logging.Formatter(config.logging.format))
        root_logger.addHandler(file_handler)

    return logging.getLogger(__name__)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)