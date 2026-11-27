"""RequirementsQualityAgent — проверяет каждое требование на критерии ISO/IEC/IEEE 29148:
однозначность, проверяемость, атомарность, полнота (без TBD), наличие субъекта."""
from __future__ import annotations

import re

from ..knowledge.checklist import PASSIVE_NO_ACTOR, VAGUE_TERMS, WEAK_PHRASES
from ..models import AnalysisState, Issue, SectionScore, Severity
from .base import BaseAgent
from ..batching import batches

NFR_HINT = re.compile(r"(время (?:отклика|ответа|обработки|восстановления|хранения)|срок хранения|нагрузк|доступность|производительност|скорость|объ[её]м (?:памяти|данных)|\bSLA\b|\bRPO\b|\bRTO\b)", re.I)
HAS_NUMBER = re.compile(r"\d")
# «служба безопасности», «отдел качества»: the term names an organisational unit, not a vague property.
UNIT_NAME = re.compile(r"(?:служб|отдел|департамент|подразделени|центр|политик|специалист|сотрудник)\w*\s+$", re.I)


def vague_hit(term: str, low: str) -> bool:
    for m in re.finditer(r"(?<![а-яёa-z])" + re.escape(term), low):
        if not UNIT_NAME.search(low[max(0, m.start() - 30):m.start()]):
            return True
    return False


class RequirementsQualityAgent(BaseAgent):
    name = "quality"
    role = "Качество формулировок требований (ISO 29148)"

    def run_rules(self, state: AnalysisState) -> None:
        bad_reqs: set[str] = set()
        for r in state.requirements:
            low = r.text.lower()
            for term, why in VAGUE_TERMS.items():
                if vague_hit(term, low):
                    bad_reqs.add(r.id)
                    state.add_issue(Issue(
                        agent=self.name, category="ambiguity", severity=Severity.major,
                        title=f"Неизмеримая формулировка «{term}…»", description=why,
                        location=r.id, evidence=r.text, standard_ref="ISO/IEC/IEEE 29148: Unambiguous, Verifiable",
                        suggestion="Замените на измеримый критерий с числом и единицей измерения."))
                    break  # одно ambiguity-замечание на требование достаточно
            for phrase, why in WEAK_PHRASES.items():
                if phrase in low:
                    bad_reqs.add(r.id)
                    state.add_issue(Issue(
                        agent=self.name, category="incomplete", severity=Severity.major,
                        title=f"Неполное/необязательное требование («{phrase}»)", description=why,
                        location=r.id, evidence=r.text, standard_ref="ISO/IEC/IEEE 29148: Complete, Necessary",
                        suggestion="Перечислите варианты полностью и укажите приоритет (Must/Should/Could)."))
                    break
            if any(re.search(p, low) for p in PASSIVE_NO_ACTOR) and "систем" not in low:
                state.add_issue(Issue(
                    agent=self.name, category="no_actor", severity=Severity.minor,
                    title="Не указан исполнитель действия", description="Пассивный залог: неясно, кто/что выполняет действие.",
                    location=r.id, evidence=r.text, standard_ref="ISO/IEC/IEEE 29148: requirement construct",
                    suggestion="Формулируйте: «Система должна <действие> <объект> <условие>»."))
            if NFR_HINT.search(low) and not HAS_NUMBER.search(low):
                bad_reqs.add(r.id)
                state.add_issue(Issue(
                    agent=self.name, category="not_verifiable", severity=Severity.major,
                    title="Нефункциональное требование без числового значения",
                    description="Требование к характеристике системы нельзя проверить без метрики.",
                    location=r.id, evidence=r.text, standard_ref="ISO/IEC 25010; ISO/IEC/IEEE 29148: Verifiable",
                    suggestion="Добавьте метрику, порог [уточнить] и условия измерения [уточнить]."))
            if len(re.findall(r"(?:,| и |;)", r.text)) >= 4 and len(r.text) > 140:
                state.add_issue(Issue(
                    agent=self.name, category="not_atomic", severity=Severity.minor,
                    title="Составное требование", description="В одном пункте несколько требований — их сложно тестировать и трассировать.",
                    location=r.id, evidence=r.text[:300], standard_ref="ISO/IEC/IEEE 29148: Singular",
                    suggestion="Разбейте на отдельные пронумерованные требования."))
        n = max(len(state.requirements), 1)
        state.scores.append(SectionScore(name="Ясность требований", score=round(100 * (1 - len(bad_reqs) / n), 1) if state.requirements else 0))

    def run_llm(self, state: AnalysisState) -> None:
        reqs = state.requirements
        existing = {(i.location, i.category) for i in state.issues}
        checked=0
        for group in batches(reqs,30):
            state.log(f"[quality] LLM покрытие до запроса: {checked}/{len(reqs)}")
            batch = "\n".join(f"{r.id}: {r.text}" for r in group)
            data = self.llm.chat_json(
                "Ты — эксперт по инженерии требований (ISO/IEC/IEEE 29148) в банке. Находишь только реальные "
                "проблемы, без придирок. Каждое замечание должно опираться на конкретный текст.",
                "Проверь требования на: неоднозначность, непроверяемость, неполноту, неатомарность, "
                "техническую нереализуемость, смешение требования и решения.\n"
                f"{batch}\n\nФормат: [{{\"req_id\": \"REQ-001\", \"category\": \"ambiguity|not_verifiable|incomplete|"
                "not_atomic|infeasible|solution_bias\", \"severity\": \"critical|major|minor\", \"title\": \"...\", "
                "\"description\": \"...\", \"suggestion\": \"переписанное требование\"}]. Пустой список, если всё хорошо.")
            if not isinstance(data,list): raise ValueError("Expected array")
            checked+=len(group)
            state.log(f"[quality] LLM проверено: {checked}/{len(reqs)}")
            for it in data:
                if not isinstance(it,dict) or it.get("req_id") not in {r.id for r in group}: continue
                if it.get("severity") not in ("critical","major","minor") or not all(isinstance(it.get(k),str) and it[k].strip() for k in ("title","description")): continue
                key = (it.get("req_id"), it.get("category"))
                if key in existing:
                    continue
                req = next((r for r in reqs if r.id == it.get("req_id")), None)
                if not req:
                    continue
                existing.add(key)
                state.add_issue(Issue(
                    agent=self.name + "+llm", category=it.get("category", "ambiguity"),
                    severity=Severity(it.get("severity", "minor")), title=it.get("title", ""),
                    description=it.get("description", ""), location=it.get("req_id"),
                    evidence=req.text if req else None, suggestion=it.get("suggestion"),
                    standard_ref="ISO/IEC/IEEE 29148"))
