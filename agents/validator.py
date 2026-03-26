from __future__ import annotations

from typing import Any, Optional

from llm_client import LLMClient
from models import DecisionResult, ToolRiskSignals


class FinalValidationAgent:
    """
    Final validation agent ensures the decision JSON is correct, structured, and consistent.
    """

    SYSTEM_PROMPT = (
        "You are a final validation agent for a strict fraud decision JSON schema. "
        "Return JSON only. Correct any formatting or consistency issues."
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

    def run(
        self,
        *,
        decision_result: DecisionResult,
        transaction: dict[str, Any],
        risk_signals: ToolRiskSignals,
        available_policy_citations: list[str],
    ) -> DecisionResult:
        expected = self._expected_decision(risk_signals.risk_score)
        repaired = DecisionResult(
            decision=decision_result.decision,
            confidence=max(0.0, min(1.0, float(decision_result.confidence))),
            reasoning=[str(r).strip() for r in decision_result.reasoning if str(r).strip()],
            policy_citations=[str(c) for c in decision_result.policy_citations if str(c).strip()],
            signals_triggered=[str(s) for s in decision_result.signals_triggered if str(s).strip()],
            explanation_map={
                str(k): str(v) for k, v in (decision_result.explanation_map or {}).items() if str(k).strip() and str(v).strip()
            },
            risk_score=max(0.0, min(1.0, float(getattr(decision_result, "risk_score", 0.0)))),
        )

        # Deterministic structural repairs.
        if repaired.decision not in {"Low Risk", "Medium Risk", "High Risk"}:
            repaired.decision = expected
        if not repaired.reasoning:
            repaired.reasoning = ["Validation repair: reasoning was missing; populated from rule signals and policy context."]
        if not repaired.policy_citations:
            repaired.policy_citations = available_policy_citations[:2]
        # Enforce citations subset if possible.
        repaired.policy_citations = [c for c in repaired.policy_citations if c in set(available_policy_citations)]
        if not repaired.policy_citations:
            repaired.policy_citations = available_policy_citations[:2]

        if self.use_mock:
            repaired.decision = expected
            # Ensure explanation_map aligns with signals_triggered after repair.
            repaired.explanation_map = {k: v for k, v in repaired.explanation_map.items() if k in set(repaired.signals_triggered)}
            repaired.risk_score = max(0.0, min(1.0, float(risk_signals.risk_score)))
            return repaired

        user_prompt = (
            f"Transaction:\n{transaction}\n\n"
            f"Rule-engine risk signals:\n{risk_signals.model_dump()}\n\n"
            f"Expected decision category:\n{expected}\n\n"
            f"Available policy citations allowed:\n{available_policy_citations}\n\n"
            f"Current decision output:\n{repaired.model_dump()}\n\n"
            "Validate and correct the JSON. Ensure decision matches expected category, confidence is 0..1, "
            "reasoning is a non-empty list, and policy_citations are allowed citation strings."
        )
        validated = self.llm_client.chat_json(
            system_prompt=self.SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=DecisionResult,
        )

        # Final deterministic clamp to enforce strict requirements.
        validated.decision = expected
        validated.confidence = max(0.0, min(1.0, float(validated.confidence)))
        if not validated.reasoning:
            validated.reasoning = repaired.reasoning
        if not validated.policy_citations:
            validated.policy_citations = repaired.policy_citations
        validated.policy_citations = [c for c in validated.policy_citations if c in set(available_policy_citations)]
        if not validated.policy_citations:
            validated.policy_citations = repaired.policy_citations
        validated.risk_score = max(0.0, min(1.0, float(risk_signals.risk_score)))

        # Enforce explainability alignment deterministically.
        validated.signals_triggered = [s for s in validated.signals_triggered if s in set(repaired.signals_triggered) or s in repaired.signals_triggered]
        validated.explanation_map = {k: v for k, v in (validated.explanation_map or {}).items() if k in set(validated.signals_triggered)}
        if not validated.signals_triggered:
            validated.signals_triggered = repaired.signals_triggered
        if not validated.explanation_map:
            validated.explanation_map = repaired.explanation_map
        return validated

