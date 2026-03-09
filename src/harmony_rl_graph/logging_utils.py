from __future__ import annotations

import logging

DEFAULT_LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
DEFAULT_DATE_FORMAT = "%H:%M:%S"


def configure_logging(level: str = "INFO") -> None:
    normalized = (level or "INFO").upper()
    log_level = getattr(logging, normalized, logging.INFO)
    root_logger = logging.getLogger()
    if not getattr(configure_logging, "_configured", False):
        logging.basicConfig(level=log_level, format=DEFAULT_LOG_FORMAT, datefmt=DEFAULT_DATE_FORMAT)
        configure_logging._configured = True
    root_logger.setLevel(log_level)
    for handler in root_logger.handlers:
        handler.setLevel(log_level)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def silence_logger_tree(prefix: str) -> None:
    null_handler = logging.NullHandler()
    candidate_names = {prefix}
    candidate_names.update(
        name
        for name in logging.root.manager.loggerDict
        if isinstance(name, str) and (name == prefix or name.startswith(prefix + "."))
    )
    for name in sorted(candidate_names):
        logger = logging.getLogger(name)
        logger.handlers.clear()
        logger.addHandler(null_handler)
        logger.propagate = False
        logger.setLevel(logging.CRITICAL + 1)
