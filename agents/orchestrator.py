from __future__ import annotations

from typing import Any, Optional

from llm_client import LLMClient
from models import OrchestratorRequest


class OrchestratorAgent:
    """
    LLM-based orchestration agent.

    Note: the system flow is still enforced by code (MCP layer + main pipeline),
    but the orchestrator can adapt thresholds / refinement budget.
    """

    SYSTEM_PROMPT = (
        "You are an orchestration agent for an explainable fraud detection pipeline. "
        "Your job is to output JSON describing how many refinement rounds to allow and "
        "what critic score threshold should trigger refinement. "
        "Do not include any other text."
    )

    def __init__(self, *, llm_client: Optional[LLMClient], use_mock: bool) -> None:
        self.llm_client = llm_client
        self.use_mock = use_mock or llm_client is None

    def run(self, *, tool_outputs: dict[str, Any], transaction: dict[str, Any]) -> OrchestratorRequest:
        if self.use_mock:
            # In mock mode we always allow at least one refinement round.
            # This ensures the self-reflection loop is exercised on sample data.
            max_refinement_rounds = 1
            return OrchestratorRequest(
                strategy="hybrid_rules_policy_with_reflection",
                max_refinement_rounds=max_refinement_rounds,
                critic_threshold=0.8,
            )

        user_prompt = (
            f"Transaction summary:\n{transaction}\n\n"
            f"Baseline risk signals (from rules/policy tooling):\n{tool_outputs}\n\n"
            "Return a JSON object with: strategy, max_refinement_rounds (0..2), critic_threshold (0..1)."
        )
        return self.llm_client.chat_json(
            system_prompt=self.SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=OrchestratorRequest,
        )

