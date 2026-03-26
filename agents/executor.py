from __future__ import annotations

from typing import Any, Optional

from llm_client import LLMClient
from models import DecisionResult, ToolRiskSignals


class ExecutorAgent:
    """
    Executor analyzes the transaction using:
    - deterministic risk signals (rules engine output)
    - retrieved policy chunks (keyword-based retriever)

    In non-mock mode, an LLM generates explainable reasoning and citations while
    keeping the decision consistent with the risk signals.
    """

    SYSTEM_PROMPT = (
        "You are an executor agent that produces a strict fraud risk decision JSON. "
        "Return JSON only and follow the provided schema exactly."
    )

    DECISION_THRESHOLDS = ((0.0, 0.33, "Low Risk"), (0.33, 0.66, "Medium Risk"), (0.66, 1.0, "High Risk"))

    def __init__(self, *, llm_client: Optional[LLMClient], use_mock: bool) -> None:
        self.llm_client = llm_client
        self.use_mock = use_mock or llm_client is None

    @staticmethod
    def _decision_from_risk_score(risk_score: float) -> str:
        rs = max(0.0, min(1.0, float(risk_score)))
        for lo, hi, label in ExecutorAgent.DECISION_THRESHOLDS:
            if lo <= rs < hi:
                return label
        return "High Risk"

    @staticmethod
    def _confidence_from_risk_score(risk_score: float, evidence_count: int) -> float:
        rs = max(0.0, min(1.0, float(risk_score)))
        # Confidence increases with risk score and number of triggered signals.
        bonus = min(0.15, 0.05 * evidence_count)
        conf = 0.35 + 0.6 * rs + bonus
        return max(0.0, min(1.0, conf))

    def run(
        self,
        *,
        transaction: dict[str, Any],
        risk_signals: ToolRiskSignals,
        policy_chunks: list[tuple[str, str]],
    ) -> DecisionResult:
        applied_signal_names = [k for k, v in risk_signals.signals.items() if v]
        evidence_count = len(applied_signal_names)

        decision = self._decision_from_risk_score(risk_signals.risk_score)
        confidence = self._confidence_from_risk_score(risk_signals.risk_score, evidence_count)

        # Citations: use retrieved policy chunk citations in priority order.
        policy_citations = [citation for citation, _ in policy_chunks[:5]]
        policy_evidence_short = policy_citations[:3]

        # Deterministic explainability scaffold (also used to keep the LLM honest).
        signals_triggered = list(applied_signal_names)
        explanation_map = dict(risk_signals.signal_details)

        # Structured explainability reasoning (portfolio-ready, stable across runs).
        base_reasoning: list[str] = [
            f"Triggered signals: {signals_triggered}",
            f"Signal explanations: {risk_signals.signal_details}",
            f"Supporting policies: {policy_evidence_short}",
        ]

        if self.use_mock:
            # Ensure min reasoning length for schema-based downstream agents.
            reasoning = list(base_reasoning[:6])
            return DecisionResult(
                decision=decision,
                confidence=confidence,
                reasoning=reasoning,
                policy_citations=policy_citations,
                signals_triggered=signals_triggered,
                explanation_map=explanation_map,
                risk_score=float(risk_signals.risk_score),
            )

        # Non-mock mode: LLM writes reasoning + citations but must respect schema.
        top_policy_context = "\n\n".join(
            f"[{citation}]\n{content[:500]}" for citation, content in policy_chunks[:4]  # keep prompt small
        )
        system_prompt = self.SYSTEM_PROMPT
        user_prompt = (
            f"Transaction:\n{transaction}\n\n"
            f"Computed rule risk signals:\n{risk_signals.model_dump()}\n\n"
            f"Candidate policy evidence (citations + excerpts):\n{top_policy_context}\n\n"
            f"Base reasoning constraints (must be reflected or improved):\n- " + "\n- ".join(base_reasoning)
            + "\n\n"
            "Output JSON with keys: decision, confidence, reasoning, policy_citations.\n"
            f"The `decision` must be exactly: {decision}.\n"
            "The `confidence` must be a float between 0 and 1 consistent with the risk score.\n"
            "The `policy_citations` must be a list of citation strings chosen from the candidate citations."
        )
        result = self.llm_client.chat_json(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=DecisionResult,
        )

        # Post-validate consistency with strict decision constraints.
        result.decision = decision
        if not result.policy_citations:
            result.policy_citations = policy_citations
        if not result.reasoning:
            result.reasoning = base_reasoning
        if len(result.reasoning) < 2:
            result.reasoning.append("Additional supporting context was derived from retrieved policy evidence.")

        # Ensure explainability fields are present even if the LLM omits them.
        result.signals_triggered = result.signals_triggered or signals_triggered
        if not result.explanation_map:
            result.explanation_map = explanation_map
        result.risk_score = float(risk_signals.risk_score)
        return result

