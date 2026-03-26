from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mcp.context_manager import ContextManager
from mcp.tool_router import ToolOutputs, ToolRouter


@dataclass(frozen=True)
class ProcessingContext:
    transaction: dict[str, Any]
    tool_outputs: ToolOutputs


class MCPOrchestrator:
    """
    MCP-style orchestration layer (non-LLM).

    Responsibilities:
    - load transaction + context (policies + rules)
    - provide a clean tool interface for the LLM agents
    """

    def __init__(self, *, data_dir: str | Path) -> None:
        self.context = ContextManager(data_dir=data_dir)
        self.tool_router: ToolRouter | None = None

    def load(self) -> None:
        self.context.load()
        self.tool_router = ToolRouter(
            transactions=self.context.transactions,
            policies_dir=self.context.policies_dir,
            rules_path=self.context.rules_path(),
        )

    def get_transaction(self, *, transaction_id: str | None = None, transaction_index: int | None = None) -> dict[str, Any]:
        if transaction_id:
            tx = self.context.get_transaction_by_id(transaction_id)
            print("[MCP] Selected transaction by id:", tx.get("transaction_id", transaction_id))
            return tx
        if transaction_index is not None:
            tx = self.context.get_transaction_by_index(transaction_index)
            print("[MCP] Selected transaction by index:", transaction_index, "id:", tx.get("transaction_id", "unknown"))
            return tx
        # Default: first transaction.
        tx = self.context.get_transaction_by_index(0)
        print("[MCP] Selected default transaction:", tx.get("transaction_id", "unknown"))
        return tx

    def prepare_context(
        self,
        *,
        transaction_id: str | None = None,
        transaction_index: int | None = None,
    ) -> ProcessingContext:
        if self.tool_router is None:
            raise RuntimeError("MCPOrchestrator is not loaded. Call load() first.")
        tx = self.get_transaction(transaction_id=transaction_id, transaction_index=transaction_index)
        tool_outputs = self.tool_router.run_all(tx=tx)
        return ProcessingContext(transaction=tx, tool_outputs=tool_outputs)

