from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


DecisionCategory = Literal["Low Risk", "Medium Risk", "High Risk"]


class DecisionResult(BaseModel):
    decision: DecisionCategory
    confidence: float = Field(..., ge=0.0, le=1.0)
    reasoning: list[str] = Field(..., min_length=1)
    policy_citations: list[str] = Field(..., min_length=0)
    # Explainability fields: which rules fired and why.
    signals_triggered: list[str] = Field(default_factory=list)
    # Per-signal explanation string derived from rule/policy evidence.
    explanation_map: dict[str, str] = Field(default_factory=dict)
    risk_score: float = Field(0.0, ge=0.0, le=1.0)


class OrchestratorRequest(BaseModel):
    strategy: str
    max_refinement_rounds: int = Field(..., ge=0, le=2)
    critic_threshold: float = Field(..., ge=0.0, le=1.0)


class PlannerStep(BaseModel):
    name: str
    description: str
    expected_output: str


class PlannerResult(BaseModel):
    steps: list[PlannerStep]


class CriticEvaluation(BaseModel):
    score: float = Field(..., ge=0.0, le=1.0)
    feedback: list[str] = Field(..., min_length=0)
    key_issues: list[str] = Field(..., min_length=0)


class ToolRiskSignals(BaseModel):
    risk_score: float = Field(..., ge=0.0, le=1.0)
    signals: dict[str, bool] = Field(default_factory=dict)
    signal_details: dict[str, str] = Field(default_factory=dict)
    applied_rules: list[str] = Field(default_factory=list)

