from __future__ import annotations

from typing import Any, Optional

from llm_client import LLMClient
from models import OrchestratorRequest, PlannerResult, PlannerStep


class PlannerAgent:
    """
    Planner agent produces an explicit execution plan (steps) for the pipeline.
    """

    SYSTEM_PROMPT = (
        "You are a planner agent for a self-reflective fraud detection pipeline. "
        "Output JSON only."
    )

    def __init__(self, *, llm_client: Optional[LLMClient], use_mock: bool) -> None:
        self.llm_client = llm_client
        self.use_mock = use_mock or llm_client is None

    def run(
        self,
        *,
        orchestration_request: OrchestratorRequest,
        transaction: dict[str, Any],
        tool_outputs: dict[str, Any],
    ) -> PlannerResult:
        if self.use_mock:
            steps = [
                PlannerStep(
                    name="executor",
                    description="Analyze transaction using rule engine signals and retrieved policy chunks; output strict decision JSON.",
                    expected_output="DecisionResult JSON (decision/confidence/reasoning/policy_citations).",
                ),
                PlannerStep(
                    name="critic",
                    description="Evaluate decision correctness, justification quality, and citation relevance; produce score and feedback.",
                    expected_output="CriticEvaluation JSON (score 0..1, feedback list).",
                ),
                PlannerStep(
                    name="refiner_optional",
                    description="If critic score is below threshold, refine the decision JSON using feedback.",
                    expected_output="Refined DecisionResult JSON.",
                ),
                PlannerStep(
                    name="validator",
                    description="Ensure the final JSON structure is correct and internally consistent with the evidence.",
                    expected_output="Final DecisionResult JSON.",
                ),
            ]
            return PlannerResult(steps=steps)

        user_prompt = (
            f"Orchestration request:\n{orchestration_request.model_dump()}\n\n"
            f"Transaction:\n{transaction}\n\n"
            f"Tool outputs (rules/policy tooling):\n{tool_outputs}\n\n"
            "Create a step plan for the pipeline. Return JSON with a `steps` array where each step has "
            "`name`, `description`, and `expected_output`."
        )
        return self.llm_client.chat_json(
            system_prompt=self.SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=PlannerResult,
        )

