from __future__ import annotations

from pathlib import Path
from typing import Any

from tools.parser import parse_transactions_txt


class ContextManager:
    """
    Loads and holds system context (transactions + policy documents).

    MCP-like responsibilities (non-LLM):
    - parse structured transactions from TXT
    - load policy documents from `data/policies/*.txt`
    - expose clean accessors for agents/tools
    """

    def __init__(
        self,
        *,
        data_dir: str | Path,
        transactions_file: str = "transactions.txt",
        policies_dir: str = "policies",
        rules_file: str = "rules.txt",
    ) -> None:
        self.data_dir = Path(data_dir)
        self.transactions_file = self.data_dir / transactions_file
        self.policies_dir = self.data_dir / policies_dir
        self.rules_file = self.data_dir / rules_file

        self.transactions: list[dict[str, Any]] = []
        self._policy_file_paths: list[Path] = []
        self._loaded = False

    def load(self) -> None:
        self.transactions = parse_transactions_txt(self.transactions_file)
        self._policy_file_paths = sorted(self.policies_dir.glob("*.txt"))
        self._loaded = True

    def assert_loaded(self) -> None:
        if not self._loaded:
            raise RuntimeError("ContextManager is not loaded. Call load() first.")

    def get_transaction_by_id(self, transaction_id: str) -> dict[str, Any]:
        self.assert_loaded()
        for tx in self.transactions:
            if str(tx.get("transaction_id", "")).strip() == str(transaction_id).strip():
                return tx
        raise KeyError(f"Transaction not found: {transaction_id}")

    def get_transaction_by_index(self, index: int) -> dict[str, Any]:
        self.assert_loaded()
        if index < 0 or index >= len(self.transactions):
            raise IndexError(f"Transaction index out of range: {index}")
        return self.transactions[index]

    def policy_paths(self) -> list[Path]:
        self.assert_loaded()
        return list(self._policy_file_paths)

    def rules_path(self) -> Path:
        return self.rules_file

