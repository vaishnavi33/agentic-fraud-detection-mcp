from __future__ import annotations

from typing import Any, Optional

from llm_client import LLMClient
from models import CriticEvaluation, DecisionResult, ToolRiskSignals


class CriticAgent:
    """
    Critic agent evaluates decision quality and assigns a score (0..1).
    """

    SYSTEM_PROMPT = (
        "You are a critic agent for explainable fraud decisions. "
        "Evaluate correctness, explainability, and alignment with rule signals and policy citations. "
        "Return JSON only."
    )

    def __init__(self, *, llm_client: Optional[LLMClient], use_mock: bool) -> None:
        self.llm_client = llm_client
        self.use_mock = use_mock or llm_client is None

    @staticmethod
    def _expected_decision(risk_score: float) -> str:
        rs = max(0.0, min(1.0, float(risk_score)))
        if rs < 0.33:
            return "Low Risk"
        if rs < 0.66:
            return "Medium Risk"
        return "High Risk"

    @staticmethod
    def _dynamic_score(
        *,
        decision_result: DecisionResult,
        risk_signals: ToolRiskSignals,
        available_policy_citations: list[str],
        expected_decision: str | None,
    ) -> tuple[float, list[str]]:
        """
        Deterministic critic scoring (portfolio-ready + testable).

        Required formula + bonuses/penalties (per spec):
          score = 0.4 + (0.5 * risk_score)
          +0.1 if policy citations exist
          +0.1 if reasoning length >= 2
          +0.1 if decision matches expected (when provided)
          penalties for missing citations / weak reasoning / mismatches
        """
        rs = max(0.0, min(1.0, float(risk_signals.risk_score)))
        score = 0.4 + (0.5 * rs)
        issues: list[str] = []

        # Citations
        if decision_result.policy_citations:
            score += 0.1
            unknown = [c for c in decision_result.policy_citations if c not in set(available_policy_citations)]
            if unknown:
                score -= 0.1
                issues.append("Policy citations include unknown citations.")
        else:
            score -= 0.15
            issues.append("Missing policy citations.")

        # Reasoning strength
        if len(decision_result.reasoning) >= 2:
            score += 0.1
        else:
            score -= 0.15
            issues.append("Weak reasoning (need >= 2 reasoning lines).")

        # Additional strong-reasoning bonus to make refinement measurable:
        # refiner should expand reasoning with signal/policy evidence.
        if len(decision_result.reasoning) >= 4:
            score += 0.1

        # Expected decision match (evaluation-aware critic)
        if expected_decision is not None:
            if decision_result.decision == expected_decision:
                score += 0.1
            else:
                score -= 0.2
                issues.append(f"Decision mismatch vs expected (expected={expected_decision}).")

        score = max(0.0, min(1.0, score))
        return score, issues

    def run(
        self,
        *,
        decision_result: DecisionResult,
        transaction: dict[str, Any],
        risk_signals: ToolRiskSignals,
        available_policy_citations: list[str],
        expected_decision: str | None = None,
    ) -> CriticEvaluation:
        if self.use_mock:
            score, issues = self._dynamic_score(
                decision_result=decision_result,
                risk_signals=risk_signals,
                available_policy_citations=available_policy_citations,
                expected_decision=expected_decision,
            )
            feedback: list[str] = []
            if decision_result.policy_citations:
                feedback.append("Policy citations were included.")
            if not issues:
                feedback.append("Decision explanation aligns with rules and policy evidence.")
            else:
                feedback.append("Some explainability/consistency issues were detected by critic scoring.")
            return CriticEvaluation(score=score, feedback=feedback, key_issues=issues)

        user_prompt = (
            f"Transaction:\n{transaction}\n\n"
            f"Rule-engine risk signals:\n{risk_signals.model_dump()}\n\n"
            f"Decision output to evaluate:\n{decision_result.model_dump()}\n\n"
            f"Available policy citation set (allowed): {available_policy_citations}\n\n"
            "Score from 0 to 1. Score should be >=0.8 if decision matches rule signals, includes "
            "clear reasoning, and cites relevant policy chunks."
        )
        eval_result = self.llm_client.chat_json(
            system_prompt=self.SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=CriticEvaluation,
        )

        # Override score with deterministic formula for realistic, testable scoring.
        score, _issues = self._dynamic_score(
            decision_result=decision_result,
            risk_signals=risk_signals,
            available_policy_citations=available_policy_citations,
            expected_decision=expected_decision,
        )
        eval_result.score = score
        return eval_result

