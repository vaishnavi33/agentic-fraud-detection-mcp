from __future__ import annotations

import json
import logging
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional


def configure_logging() -> logging.Logger:
    logger = logging.getLogger("fraud_engine")
    if logger.handlers:
        return logger

    # Keep verbose logs for production debugging in a file,
    # but keep stdout clean (only the final validated JSON should print).
    file_log_level = os.getenv("FILE_LOG_LEVEL", "INFO").upper()
    console_log_level = os.getenv("CONSOLE_LOG_LEVEL", "WARNING").upper()

    file_level = getattr(logging, file_log_level, logging.INFO)
    console_level = getattr(logging, console_log_level, logging.WARNING)

    logger.setLevel(min(file_level, console_level))
    logger.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s %(levelname)s %(name)s - %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    # File handler: full detail
    logs_dir = Path(__file__).resolve().parent / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_file = os.getenv("LOG_FILE", str(logs_dir / "fraud_engine.log"))
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(file_level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # Console handler: warnings/errors only (keeps terminal clean)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(console_level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    return logger


logger = configure_logging()


def json_dumps_safe(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=True, default=str)


def retry(
    func: Callable[[], Any],
    *,
    max_attempts: int = 3,
    base_delay_s: float = 0.5,
    jitter_s: float = 0.2,
    retry_exceptions: tuple[type[BaseException], ...] = (Exception,),
) -> Any:
    last_err: Optional[BaseException] = None
    for attempt in range(1, max_attempts + 1):
        try:
            return func()
        except retry_exceptions as e:  # noqa: BLE001 - caller decides what is retriable
            last_err = e
            if attempt >= max_attempts:
                break
            delay = base_delay_s * (2 ** (attempt - 1)) + random.uniform(0, jitter_s)
            logger.warning("Retrying after error (attempt %s/%s): %s", attempt, max_attempts, e)
            time.sleep(delay)
    assert last_err is not None
    raise last_err


@dataclass(frozen=True)
class PolicyChunk:
    citation: str
    content: str

