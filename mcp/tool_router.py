from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from models import ToolRiskSignals
from tools.retriever import Retriever
from tools.rules_engine import RulesEngine


@dataclass(frozen=True)
class ToolOutputs:
    risk_signals: ToolRiskSignals
    policy_citations: list[str]
    retrieved_policy_chunks: list[tuple[str, str]]  # (citation, content)


class ToolRouter:
    """
    Routes tool calls from agents.

    Interfaces:
    - compute risk signals via `RulesEngine`
    - retrieve relevant policy chunks via `Retriever`
    """

    def __init__(
        self,
        *,
        transactions: list[dict[str, Any]],
        policies_dir: str | Path,
        rules_path: str | Path,
    ) -> None:
        self.transactions = transactions
        self.retriever = Retriever(policies_dir)
        self.rules_engine = RulesEngine(rules_path)

    def compute_risk_signals(self, tx: dict[str, Any]) -> ToolRiskSignals:
        # History includes all transactions; RulesEngine windowing is timestamp-based.
        return self.rules_engine.compute(tx=tx, history=self.transactions)

    def retrieve_policies(self, *, tx: dict[str, Any], risk_signals: dict[str, bool]) -> list[tuple[str, str]]:
        chunks = self.retriever.retrieve(tx=tx, risk_signals=risk_signals)
        return [(c.citation, c.content) for c in chunks]

    def run_all(self, *, tx: dict[str, Any]) -> ToolOutputs:
        risk = self.compute_risk_signals(tx)
        retrieved = self.retrieve_policies(tx=tx, risk_signals=risk.signals)
        citations = [citation for citation, _ in retrieved]

        # MCP visibility: show what was selected and computed.
        tx_id = tx.get("transaction_id", "unknown")
        applied_signal_names = [k for k, v in risk.signals.items() if v]
        print("[MCP] Transaction:", tx_id)
        print("[MCP] Risk Score:", risk.risk_score)
        print("[MCP] Active Signals:", applied_signal_names)
        print("[MCP] Policies:", citations)
        return ToolOutputs(
            risk_signals=risk,
            policy_citations=citations,
            retrieved_policy_chunks=retrieved,
        )

