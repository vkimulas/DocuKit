"""Оркестратор мультиагентной системы.

    Parser ─► [Structure | Quality | Domain | Consistency]  (параллельно, общий blackboard)
                         │
                         ▼
                  ClarificationAgent ──► вопросы заказчику (human-in-the-loop)
                         │ ответы
                         ▼
                    RefinerAgent ──► улучшенное ТЗ ──► повторный анализ ──► Report (было → стало)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from .agents.clarifier import ClarificationAgent
from .agents.consistency import ConsistencyAgent
from .agents.domain import FintechDomainAgent
from .agents.quality import RequirementsQualityAgent
from .agents.refiner import RefinerAgent
from .agents.reporter import compute_overall, to_markdown
from .agents.structure import StructureAgent
from .agents.tester import TestAgent
from .agents.critic import CriticAgent
from .agents.policy import PolicyAgent
from .retrieval import KnowledgeIndex
from .profile import P
import re
from .llm import LLM
from .models import AnalysisState
from .parsing import extract_requirements, guess_title, split_sections


class TZOrchestrator:
    def __init__(self, llm: LLM | None = None, knowledge=(), local_only=False):
        self.llm = llm or LLM(local_only=local_only)
        self.knowledge = KnowledgeIndex(knowledge)
        self.critic = CriticAgent(self.llm)
        self.policy = PolicyAgent(self.llm)
        self.analyzers = [StructureAgent(self.llm), RequirementsQualityAgent(self.llm),
                          FintechDomainAgent(self.llm), ConsistencyAgent(self.llm)]
        self.clarifier = ClarificationAgent(self.llm)
        self.refiner = RefinerAgent(self.llm)
        self.tester = TestAgent(self.llm)

    # 1. Анализ + вопросы
    def analyze(self, text: str, ask_questions: bool = True, progress=None) -> AnalysisState:
        if not text.strip() or len(text)>P["max_chars"]:
            raise ValueError(f"ТЗ должно содержать от 1 до {P['max_chars']} символов. Скан PDF без текстового слоя не поддерживается.")
        def emit(stage, status):
            if progress: progress(stage, status)
        emit("parser", "running")
        state = AnalysisState(raw_text=text, title=guess_title(text),
                              mode=f"llm:{self._model()}" if self.llm.enabled else "offline (rules)")
        state.sections = split_sections(text)
        state.requirements = extract_requirements(state.sections)
        if len(state.requirements)>P["max_requirements"]:
            raise ValueError("Слишком много требований. Разделите документ на части.")
        if getattr(self.llm,"init_error",None): state.log("[llm] инициализация не удалась; режим правил")
        state.log(f"[parser] разделов: {len(state.sections)}, требований: {len(state.requirements)}")

        emit("parser", "done")
        # каждый анализатор работает на своей копии -> параллельно и без гонок, потом слияние
        def work(agent):
            emit(agent.name, "running")
            local = state.model_copy(update={"issues": [], "scores": [], "trace": []}, deep=True)
            result = agent.run(local)
            emit(agent.name, "done")
            return result

        workers = 4 if self.llm.enabled else 1
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(work, self.analyzers))
        for r in results:
            for iss in r.issues:
                state.add_issue(iss)
            state.scores.extend(r.scores)
            state.trace.extend(r.trace)
        # The same acceptance gap must not be counted twice by structure and domain.
        if any(i.category=='missing_section:acceptance' for i in state.issues):
            state.issues=[i for i in state.issues if i.category!='domain:acceptance']
            for n,i in enumerate(state.issues,1): i.id=f'ISS-{n:03d}'

        emit("policy", "running")
        self.policy.compare(state,self.knowledge)
        emit("policy", "done")
        emit("evidence", "running")
        # Only exact source substrings can be presented as quotations.
        reqs = {r.id:r.text for r in state.requirements}
        for i in state.issues:
            candidates = i.evidence_quotes or ([i.evidence] if i.evidence else [])
            if not candidates and i.location:
                candidates = [reqs[x] for x in re.findall(r'REQ-\d+', i.location) if x in reqs]
            i.evidence_quotes = list(dict.fromkeys(x for x in candidates if x and x in text))
            i.evidence_status = 'verified' if candidates and len(i.evidence_quotes)==len(set(candidates)) else ('partial' if i.evidence_quotes else ('unverified' if candidates else 'no_quote'))
            i.evidence = i.evidence_quotes[0] if i.evidence_quotes else None
        emit("evidence", "done")
        emit("retrieval", "running")
        for issue in state.issues:
            hits=self.knowledge.search(" ".join([issue.title,issue.description,issue.evidence or "",issue.suggestion or ""]))
            if hits and issue.id not in state.references: state.references[issue.id]=hits
        state.log(f"[retrieval] режим: {self.knowledge.mode}")
        if self.knowledge.warning: state.log(self.knowledge.warning)
        state.log(f"[retrieval] справочные совпадения: {len(state.references)} замечаний; применимость не подтверждена")
        emit("retrieval", "done")
        emit("critic", "running")
        self.critic.run(state)
        compute_overall(state)
        emit("critic", "done")
        if ask_questions:
            emit("clarifier", "running")
            self.clarifier.run(state)
            emit("clarifier", "done")
        emit("tester", "running")
        self.tester.run(state)
        emit("tester", "done")
        if self.llm.enabled and any("LLM-проход пропущен" in x for x in state.trace):
            state.mode += " (частичный LLM; правила сохранены)"
        state.llm_events=list(getattr(self.llm,"events",[]))
        if state.llm_events:
            used=list(dict.fromkeys(e["provider"]+":"+e["model"] for e in state.llm_events if e["status"]=="ok"))
            state.mode=("LLM: "+", ".join(used) if used else "offline (LLM unavailable)")+("; частичный LLM" if any("LLM-проход пропущен" in x for x in state.trace) else "")
        return state

    # 2. Ответы -> доработка -> повторная оценка
    def apply_answers(self, state: AnalysisState, answers: dict[str, str]) -> tuple[AnalysisState, AnalysisState, str]:
        state, improved_text = self.propose_answers(state, answers)
        new_state = self.analyze(improved_text, ask_questions=True)
        new_state.trace.insert(0, f"[orchestrator] повторный анализ после ответов: {state.overall_score} → {new_state.overall_score}")
        new_state.decisions = state.decisions.copy()
        return state, new_state, improved_text

    def propose_answers(self, state, answers):
        state = state.model_copy(deep=True)
        for q in state.questions:
            q.answer = answers.get(q.id)
        self.refiner.run(state)
        return state, RefinerAgent.build_improved_text(state)

    def report(self, state: AnalysisState, before: float | None = None) -> str:
        return to_markdown(state, before)

    @staticmethod
    def _model() -> str:
        from .config import settings
        return settings.model
