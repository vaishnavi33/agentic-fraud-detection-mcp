from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _parse_timestamp(value: str) -> datetime:
    """
    Parses common timestamp formats in sample data (ISO-8601, optional trailing Z).
    """
    v = value.strip()
    if v.endswith("Z"):
        v = v[:-1] + "+00:00"
    # fromisoformat supports offsets (e.g. +00:00).
    dt = datetime.fromisoformat(v)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _normalize_key(key: str) -> str:
    key = key.strip().lower()
    key = key.replace(" ", "_").replace("-", "_")
    return re.sub(r"[^a-z0-9_]+", "", key)


def parse_transactions_txt(path: str | Path) -> list[dict[str, Any]]:
    """
    Parses `data/transactions.txt`.

    Expected format:
    - Transactions are separated by one or more blank lines.
    - Lines are `key: value` or `key=value`.
    - Lines starting with `#` are ignored.

    Returns:
      List of transaction dicts with normalized keys:
      - amount -> float
      - timestamp -> datetime (UTC)
    """
    text = Path(path).read_text(encoding="utf-8")
    blocks = re.split(r"\n\s*\n", text.strip(), flags=re.MULTILINE)
    transactions: list[dict[str, Any]] = []

    for block in blocks:
        if not block.strip():
            continue
        tx: dict[str, Any] = {}
        for line in block.splitlines():
            raw = line.strip()
            if not raw or raw.startswith("#"):
                continue
            if ":" in raw:
                key, value = raw.split(":", 1)
            elif "=" in raw:
                key, value = raw.split("=", 1)
            else:
                continue
            k = _normalize_key(key)
            v = value.strip()
            if k == "amount":
                tx[k] = float(v)
            elif k == "timestamp":
                tx[k] = _parse_timestamp(v)
                tx["timestamp_raw"] = v
            else:
                tx[k] = v
        if tx:
            transactions.append(tx)

    return transactions

