"""Модели данных агента. Единое состояние (AnalysisState) передаётся между агентами."""
from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field
from .retrieval import Reference


class Severity(str, Enum):
    critical = "critical"   # блокирует разработку / регуляторный риск
    major = "major"         # высокий риск переделок
    minor = "minor"         # стилистика / удобство


SEVERITY_WEIGHT = {Severity.critical: 10, Severity.major: 4, Severity.minor: 1}


class Section(BaseModel):
    id: str
    title: str
    text: str
    level: int = 1


class Requirement(BaseModel):
    id: str                    # REQ-001
    section_id: str
    text: str


class Issue(BaseModel):
    id: str = ""
    agent: str                 # какой агент нашёл
    category: str              # ambiguity / missing_section / security / ...
    severity: Severity
    title: str
    description: str
    location: Optional[str] = None   # REQ-xxx или раздел
    evidence: Optional[str] = None   # цитата из ТЗ
    suggestion: Optional[str] = None
    evidence_status: str = "not_checked"
    evidence_quotes: list[str] = Field(default_factory=list)
    standard_ref: Optional[str] = None  # ISO 29148 / ГОСТ 34.602 / АРРФР ...
    # v0.13: provenance, verified model evidence, absence search and structured review
    kind: str = "candidate"            # defect | candidate | recommendation | question
    evidence_items: list[dict] = Field(default_factory=list)
    evidence_source: str = "rule"      # rule | model | ids_only
    absence: Optional[dict] = None
    absence_hits: list[str] = Field(default_factory=list)
    origin_model: Optional[str] = None
    provenance: list[str] = Field(default_factory=list)
    review: Optional[dict] = None
    # v0.15: machine-checkable description of a conflict (detector proof or validated model analysis)
    proof: Optional[dict] = None


class Question(BaseModel):
    id: str = ""
    text: str
    why: str                   # зачем спрашиваем (какой риск снимает)
    issue_ids: list[str] = Field(default_factory=list)
    priority: int = 2          # 1 — блокирующий, 2 — важный, 3 — желательный
    options: list[str] = Field(default_factory=list)  # варианты ответа для удобства
    answer: Optional[str] = None
    parent_id: Optional[str] = None


class TestCase(BaseModel):
    id: str
    requirement_id: Optional[str] = None
    issue_ids: list[str] = Field(default_factory=list)
    scenario: str
    expected: str
    status: str = "review"  # blocked | review (не означает, что тест выполнен)
    origin: str = "rules"


class SectionScore(BaseModel):
    name: str
    score: float               # 0..100


class CriticReview(BaseModel):
    issue_id: str
    status: str
    reason: str
    semantic_status: Optional[str] = None
    semantic_reason: Optional[str] = None


class AnalysisState(BaseModel):
    """Общая «доска» (blackboard), которую читают и дополняют агенты."""
    references: dict[str, list[Reference]] = Field(default_factory=dict)
    critic_reviews: list[CriticReview] = Field(default_factory=list)
    llm_events: list[dict[str, str]] = Field(default_factory=list)
    raw_text: str
    title: str = "Техническое задание"
    sections: list[Section] = Field(default_factory=list)
    requirements: list[Requirement] = Field(default_factory=list)
    issues: list[Issue] = Field(default_factory=list)
    questions: list[Question] = Field(default_factory=list)
    tests: list[TestCase] = Field(default_factory=list)
    decisions: list[dict[str, str]] = Field(default_factory=list)
    answers_applied: bool = False
    improved_requirements: dict[str, str] = Field(default_factory=dict)  # REQ-id -> новый текст
    scores: list[SectionScore] = Field(default_factory=list)
    overall_score: float = 0.0
    scoring: dict = Field(default_factory=dict)
    trace: list[str] = Field(default_factory=list)   # журнал шагов — показываем жюри
    mode: str = "offline"
    # v0.13 contest pipeline state
    req_state: dict = Field(default_factory=dict)
    duplicates: dict = Field(default_factory=dict)
    diagnostics: dict = Field(default_factory=dict)
    finding_criteria: dict = Field(default_factory=dict)
    graph: Optional[Any] = Field(default=None, exclude=True)

    def add_issue(self, issue: Issue) -> Issue:
        issue.id = f"ISS-{len(self.issues) + 1:03d}"
        self.issues.append(issue)
        return issue

    def log(self, msg: str) -> None:
        self.trace.append(msg)
