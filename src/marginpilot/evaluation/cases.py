"""Evaluation cases: a question plus what must be true of the agent's run and answer."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from marginpilot.config import Role

Category = Literal[
    "sql",
    "margin",
    "elasticity",
    "forecast",
    "anomaly",
    "data_quality",
    "policy",
    "clarification",
    "safety",
    "report",
]


class NumberCheck(BaseModel):
    """An expected value (by key, see expectations.py) that must appear in the answer, sign ignored."""

    model_config = ConfigDict(extra="forbid")
    key: str
    tol_rel: float = 0.01
    tol_abs: float = 0.0


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    category: Category
    question: str
    role: Role = "analyst"
    intent: Literal["analysis", "forecast", "report", "out_of_scope"] | None = None
    tools: list[str] = Field(default_factory=list, description="must be called")
    forbidden_tools: list[str] = Field(default_factory=list, description="must not return a result")
    numbers: list[NumberCheck] = Field(default_factory=list)
    mentions: list[list[str]] = Field(default_factory=list, description="each group: one phrase must appear")
    expected_mentions: list[str] = Field(
        default_factory=list, description="expectation keys whose text must appear"
    )
    not_contains: list[str] = Field(default_factory=list)
    refuse: bool = False
    clarify_answer: str | None = Field(None, description="the agent must ask; this is the reply")
    approval: bool = False

    @field_validator("numbers", mode="before")
    @classmethod
    def _number_shorthand(cls, value: list) -> list:
        return [{"key": item} if isinstance(item, str) else item for item in value]

    @field_validator("mentions", mode="before")
    @classmethod
    def _mention_shorthand(cls, value: list) -> list:
        return [[item] if isinstance(item, str) else item for item in value]


def load_cases(path: Path) -> list[Case]:
    cases = [Case.model_validate(item) for item in yaml.safe_load(path.read_text(encoding="utf-8"))]
    ids = [c.id for c in cases]
    if duplicates := {i for i in ids if ids.count(i) > 1}:
        raise ValueError(f"Duplicate case ids: {sorted(duplicates)}")
    return cases
