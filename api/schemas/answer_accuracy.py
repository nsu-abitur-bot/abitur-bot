from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class AccuracyDataset(BaseModel):
    sha256: str
    total: int


class AccuracyRunSummary(BaseModel):
    id: str
    dataset_sha256: str
    started_at: datetime
    finished_at: datetime | None
    status: Literal["running", "completed", "failed"]
    passed: int | None
    total: int | None
    pass_rate: float | None


class AccuracyCase(BaseModel):
    id: str
    question: str
    passed: bool
    reference_answer: str
    source: str
    history: list[dict[str, str]] = Field(default_factory=list)
    judge_criteria: str | None = None
    answer: str | None = None
    judge_score: int | None = None
    judge_reasoning: str | None = None
    error: str | None = None


class AccuracyRunDetails(AccuracyRunSummary):
    error: str | None
    results: list[AccuracyCase]


class AccuracyMonth(BaseModel):
    month: str
    run: AccuracyRunSummary


class AccuracyDashboard(BaseModel):
    dataset: AccuracyDataset | None
    active_id: str | None = None
    monthly: list[AccuracyMonth] = Field(default_factory=list)
    runs: list[AccuracyRunSummary] = Field(default_factory=list)
    has_more: bool = False


class AccuracyStart(BaseModel):
    id: str
