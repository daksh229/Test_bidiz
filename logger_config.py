import logging
import sys


def get_logger(name: str) -> logging.Logger:
    """Return a logger that writes to stdout with timestamp + level + module name."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(
            "[%(asctime)s] %(levelname)-8s %(name)s — %(message)s",
            datefmt="%H:%M:%S",
        ))
        logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    # Prevent double-logging if root logger also has handlers
    logger.propagate = False
    return logger
