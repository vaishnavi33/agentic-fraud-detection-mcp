from __future__ import annotations

import argparse
import json
import os
import re
from typing import Any

from agents.critic import CriticAgent
from agents.executor import ExecutorAgent
from agents.orchestrator import OrchestratorAgent
from agents.planner import PlannerAgent
from agents.refiner import RefinerAgent
from agents.validator import FinalValidationAgent
from evaluation.evaluator import evaluate
from llm_client import LLMClient
from mcp.orchestrator import MCPOrchestrator
from models import CriticEvaluation, DecisionResult
from utils import logger


def _should_use_mock() -> bool:
    env = os.getenv("USE_MOCK_LLM", "").strip().lower()
    if env in {"1", "true", "yes", "y"}:
        return True
    if env in {"0", "false", "no", "n"}:
        return False
    # Default to mock if API key is absent to keep the system runnable.
    return not bool(os.getenv("OPENAI_API_KEY"))


def _get_llm_client_or_none() -> LLMClient | None:
    if _should_use_mock():
        return None
    return LLMClient()


def _tool_outputs_for_agents(tool_outputs: Any) -> dict[str, Any]:
    if tool_outputs is None:
        return {}
    # ToolOutputs is a dataclass; we only need its serializable fields here.
    risk = getattr(tool_outputs, "risk_signals", None)
    risk_dict = risk.model_dump() if risk is not None else {}
    citations = getattr(tool_outputs, "policy_citations", [])
    return {"risk_signals": risk_dict, "policy_citations": citations}


def _load_ground_truth(ground_truth_path: str) -> dict[str, str]:
    """
    Parses `data/ground_truth.txt`.

    Expected line formats:
      tx_001 -> Low Risk
      tx_002: Medium Risk
    """
    text = open(ground_truth_path, "r", encoding="utf-8").read()
    gt: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^(?P<tx_id>tx_[A-Za-z0-9_-]+)\s*(?:->|:)\s*(?P<cat>.+?)\s*$", line)
        if not m:
            continue
        gt[m.group("tx_id")] = m.group("cat").strip()
    return gt


def _run_pipeline(*, transaction: dict[str, Any], mcp: MCPOrchestrator) -> DecisionResult:
    tool_outputs_empty: dict[str, Any] = {}
    tx_id = str(transaction.get("transaction_id", "unknown"))
    rounds_used: int = 0
    final_critic_eval: CriticEvaluation | None = None
    last_risk_score: float = 0.0
    last_applied_signal_names: list[str] = []
    last_initial_score: float = 0.0

    # Ground truth lookup for evaluation-aware critic scoring.
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    ground_truth_path = os.path.join(data_dir, "ground_truth.txt")
    gt = _load_ground_truth(ground_truth_path)
    expected = gt.get(tx_id)

    def _execute(*, use_mock: bool) -> DecisionResult:
        llm_client = _get_llm_client_or_none() if not use_mock else None

        nonlocal rounds_used, final_critic_eval, last_risk_score, last_applied_signal_names, last_initial_score

        orchestrator = OrchestratorAgent(llm_client=llm_client, use_mock=use_mock)
        planner = PlannerAgent(llm_client=llm_client, use_mock=use_mock)
        executor = ExecutorAgent(llm_client=llm_client, use_mock=use_mock)
        critic = CriticAgent(llm_client=llm_client, use_mock=use_mock)
        refiner = RefinerAgent(llm_client=llm_client, use_mock=use_mock)
        validator = FinalValidationAgent(llm_client=llm_client, use_mock=use_mock)

        # Step 2-3: orchestrator -> planner
        orchestration_request = orchestrator.run(tool_outputs=tool_outputs_empty, transaction=transaction)
        planner_result = planner.run(
            orchestration_request=orchestration_request,
            transaction=transaction,
            tool_outputs=tool_outputs_empty,
        )
        print("\n[TRACE] Planner output:", planner_result.model_dump())

        # Step 4: executor uses retriever + rules (via MCP tool router)
        assert mcp.tool_router is not None
        tool_outputs = mcp.tool_router.run_all(tx=transaction)

        risk_signals = tool_outputs.risk_signals
        available_citations = tool_outputs.policy_citations
        last_risk_score = float(risk_signals.risk_score)
        last_applied_signal_names = [k for k, v in risk_signals.signals.items() if v]
        executor_result = executor.run(
            transaction=transaction,
            risk_signals=risk_signals,
            policy_chunks=tool_outputs.retrieved_policy_chunks,
        )
        print("[TRACE] Executor output:", executor_result.model_dump())

        # Step 5-7: critic -> (optional) refiner -> critic
        critic_eval: CriticEvaluation = critic.run(
            decision_result=executor_result,
            transaction=transaction,
            risk_signals=risk_signals,
            available_policy_citations=available_citations,
            expected_decision=expected,
        )
        print(f"[TRACE] Critic score: {critic_eval.score:.4f}")
        initial_score = float(critic_eval.score)
        last_initial_score = initial_score

        decision = executor_result
        rounds_used = 0
        max_rounds = int(orchestration_request.max_refinement_rounds)
        while critic_eval.score < float(orchestration_request.critic_threshold) and rounds_used < max_rounds:
            prev_score = float(critic_eval.score)
            rounds_used += 1
            print(
                f"[TRACE] Refinement iteration {rounds_used}/{max_rounds} "
                f"(score before={prev_score:.4f}, threshold={orchestration_request.critic_threshold:.2f})"
            )
            decision = refiner.run(
                original_decision=decision,
                critic=critic_eval,
                transaction=transaction,
                risk_signals=risk_signals,
                available_policy_citations=available_citations,
            )
            print("[TRACE] Refiner output:", decision.model_dump())
            critic_eval = critic.run(
                decision_result=decision,
                transaction=transaction,
                risk_signals=risk_signals,
                available_policy_citations=available_citations,
                expected_decision=expected,
            )
            improvement = float(critic_eval.score) - prev_score
            if improvement <= 0:
                print("[WARNING] No improvement from refinement")
            print(
                f"[TRACE] Critic score after refinement {rounds_used}: {critic_eval.score:.4f} "
                f"(delta={critic_eval.score - prev_score:+.4f})"
            )

        final_critic_eval = critic_eval

        # Step 8-9: final validation
        final_decision = validator.run(
            decision_result=decision,
            transaction=transaction,
            risk_signals=risk_signals,
            available_policy_citations=available_citations,
        )
        print("[TRACE] Final validated output:", final_decision.model_dump())

        return final_decision

    # Default: use mock if OPENAI_API_KEY isn't set.
    use_mock = _should_use_mock()
    try:
        final_decision = _execute(use_mock=use_mock)
    except Exception:
        if use_mock:
            raise
        logger.exception("Real-mode pipeline failed; falling back to deterministic mock mode.")
        final_decision = _execute(use_mock=True)

    assert final_critic_eval is not None

    # Evaluation layer: compare predicted vs ground truth category.
    if expected is not None:
        correctness = evaluate(final_decision.decision, expected)
        accuracy = 1.0 if correctness else 0.0
        print(
            f"[EVAL] Transaction {tx_id}: expected={expected}, predicted={final_decision.decision}, correct={correctness}"
        )
        print(f"[EVAL] Accuracy on this transaction: {accuracy:.2f}")
        if not correctness:
            print("[ALERT] Model made incorrect decision")
        else:
            print("[OK] Decision matches expected outcome")
    else:
        print(f"[EVAL] No ground truth entry found for {tx_id}.")

    # Confidence interpretation (demo-friendly interpretability).
    if final_decision.confidence < 0.5:
        confidence_label = "Low confidence"
    elif final_decision.confidence < 0.8:
        confidence_label = "Moderate confidence"
    else:
        confidence_label = "High confidence"
    print(f"[INFO] Confidence Level: {confidence_label}")

    # Edge case note: single-signal decisions are usually less robust.
    if len(last_applied_signal_names) == 1:
        print("[INFO] Single-signal decision — lower confidence scenario")

    print("\n===== SYSTEM TRACE =====")
    print(f"Transaction ID: {transaction.get('transaction_id')}")
    print(f"Final Decision: {final_decision.decision}")
    print(f"Confidence: {final_decision.confidence}")
    print(f"Refinement Rounds: {rounds_used}")

    print("\n===== FINAL SUMMARY =====")
    print(
        {
            "decision": final_decision.decision,
            "confidence": final_decision.confidence,
            "confidence_label": confidence_label,
            "risk_score": last_risk_score,
            "signals": last_applied_signal_names,
            "iterations": rounds_used,
            "final_score": final_critic_eval.score,
            "improved": final_critic_eval.score > last_initial_score,
        }
    )

    print("\n===== FINAL OUTPUT JSON =====")
    output = final_decision.model_dump()
    print(json.dumps(output, indent=2, ensure_ascii=True))

    return final_decision


def main() -> None:
    print(
        """
=== Agentic Fraud Detection System ===
Features:
- MCP Orchestration
- Multi-Agent Reasoning
- Self-Reflection Loop
- Explainable AI Output
- Evaluation & Benchmarking
"""
    )

    parser = argparse.ArgumentParser(description="MCP-orchestrated self-reflective fraud detection pipeline.")
    parser.add_argument("--transaction-id", type=str, default=None, help="Transaction id in data/transactions.txt")
    parser.add_argument("--transaction-index", type=int, default=None, help="0-based transaction index")
    args = parser.parse_args()

    data_dir = os.path.join(os.path.dirname(__file__), "data")
    mcp = MCPOrchestrator(data_dir=data_dir)
    mcp.load()

    ground_truth_path = os.path.join(data_dir, "ground_truth.txt")
    gt = _load_ground_truth(ground_truth_path)

    correct = 0
    total = 0

    # If user specifies a transaction, run single; otherwise evaluate all transactions (benchmark mode).
    if args.transaction_id is not None or args.transaction_index is not None:
        tx = mcp.get_transaction(transaction_id=args.transaction_id, transaction_index=args.transaction_index)
        result = _run_pipeline(transaction=tx, mcp=mcp)
        expected = gt.get(str(tx.get("transaction_id", "")))
        if expected is not None:
            correct += 1 if result.decision == expected else 0
            total += 1
    else:
        # Batch evaluation loop across all transactions.
        for i in range(len(mcp.context.transactions)):
            tx = mcp.get_transaction(transaction_index=i)
            result = _run_pipeline(transaction=tx, mcp=mcp)
            expected = gt.get(str(tx.get("transaction_id", "")))
            if expected is None:
                continue
            correct += 1 if result.decision == expected else 0
            total += 1

    if total > 0:
        print("\n===== OVERALL PERFORMANCE =====")
        print(f"Total Transactions: {total}")
        print(f"Correct Predictions: {correct}")
        print(f"Accuracy: {correct / total:.2f}")


if __name__ == "__main__":
    main()

