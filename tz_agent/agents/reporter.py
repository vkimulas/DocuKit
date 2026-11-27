"""ReportAgent — итоговая оценка качества ТЗ и отчёт (Markdown)."""
from __future__ import annotations

from collections import Counter

from ..models import AnalysisState, Severity

from ..profile import P
WEIGHTS = {k: v / sum(P["weights"].values()) for k, v in P["weights"].items()}
SEV_RU = {Severity.critical: "🔴 Критично", Severity.major: "🟠 Существенно", Severity.minor: "🟡 Незначительно"}


def compute_overall(state: AnalysisState) -> float:
    # Score from deterministic dimensions; hypotheses are reported separately, not silently scored.
    # Normalize by unique affected requirements, not by count of LLM messages.
    import re
    weighted=sum(WEIGHTS.get(s.name,0)*s.score for s in state.scores)
    w=sum(WEIGHTS.get(s.name,0) for s in state.scores) or 1
    critical=[i for i in state.issues if i.severity==Severity.critical and not i.agent.endswith('+llm')]
    hypotheses=[i for i in state.issues if i.agent.endswith('+llm')]
    # Rules themselves are heuristic. Cap when potentially critical rule findings remain.
    base=round(weighted/w,1)
    state.overall_score=round(min(79 if critical else 100,base),1)
    state.scoring={'version':'0.5-rules-v1','base':base,'critical_cap':bool(critical),'critical_rule_findings':len(critical),'llm_hypotheses':len(hypotheses),'critical_llm_hypotheses':sum(i.severity==Severity.critical for i in hypotheses),'method':'Взвешенная оценка правил; ограничение 79 при критическом замечании правил. Гипотезы LLM показываются отдельно и не изменяют балл.'}
    return state.overall_score


def verdict(score: float) -> str:
    if score >= 80:
        return "Высокий эвристический балл; готовность подтверждает аналитик"
    if score >= 60:
        return "ТЗ требует доработки до начала разработки"
    if score >= 40:
        return "ТЗ имеет серьёзные пробелы — высокий риск переделок"
    return "ТЗ не готово: нужна повторная проработка с заказчиком"


def to_markdown(state: AnalysisState, before: float | None = None) -> str:
    cnt = Counter(i.severity for i in state.issues)
    L = [f"# Отчёт о качестве ТЗ: {state.title}", "",
         f"**Итоговая оценка: {state.overall_score} / 100** — {verdict(state.overall_score)}"]
    if before is not None:
        L.append(f"\nДо уточнений: {before} → после: {state.overall_score} (**{state.overall_score - before:+.1f}**)")
    L += ["", "Оценка — эвристический индикатор, не подтверждение соответствия стандартам. Ссылки на стандарты справочные и требуют проверки применимости.", "", f"Режим: `{state.mode}` · разделов: {len(state.sections)} · требований: {len(state.requirements)} · "
          f"замечаний: {len(state.issues)} (критичных {cnt[Severity.critical]}, существенных {cnt[Severity.major]}, "
          f"незначительных {cnt[Severity.minor]})", "", "## Оценка по измерениям", "",
          "| Измерение | Балл | Вес |", "|---|---|---|"]
    for s in state.scores:
        L.append(f"| {s.name} | {s.score} | {int(WEIGHTS.get(s.name, 0) * 100)}% |")
    if state.scoring:
        L += ["", "Методика: " + state.scoring.get("method", ""), f"Гипотезы LLM: {state.scoring.get('llm_hypotheses',0)}; критические гипотезы: {state.scoring.get('critical_llm_hypotheses',0)}."]
    if state.questions:
        L += ["", "## Уточняющие вопросы заказчику", ""]
        for q in state.questions:
            L.append(f"**{q.id} (приоритет {q.priority}).** {q.text}  ")
            L.append(f"_Зачем:_ {q.why}" + (f"  \n_Варианты:_ {' / '.join(q.options)}" if q.options else ""))
            if q.answer:
                L.append(f"  \n_Ответ:_ {q.answer}")
            L.append("")
    L += ["## Замечания", ""]
    for sev in (Severity.critical, Severity.major, Severity.minor):
        items = [i for i in state.issues if i.severity == sev]
        if not items:
            continue
        L += [f"### {SEV_RU[sev]} ({len(items)})", ""]
        for i in items:
            L.append(f"- **{i.id} · {i.title}**" + (f" — `{i.location}`" if i.location else ""))
            L.append(f"  {i.description}")
            for quote in i.evidence_quotes:
                L.append(f"  > {quote[:250]}")
            L.append(f"  Доказательство: {i.evidence_status}")
            if i.suggestion:
                L.append(f"  ✅ {i.suggestion}")
            if i.standard_ref:
                L.append(f"  📘 {i.standard_ref}")
        L.append("")
    if state.critic_reviews:
        L += ["## Независимая перепроверка (рекомендательная)", ""]
        for r in state.critic_reviews:
            L.append(f"- {r.issue_id}: {r.status} — {r.reason}" + (f" LLM: {r.semantic_status} — {r.semantic_reason}" if r.semantic_status else ""))
    if state.references:
        L += ["", "## Справочные совпадения базы знаний (не подтверждение применимости)", ""]
        for iid, refs in state.references.items():
            for r in refs:
                L += [f"- {iid} / {r.id}: {r.source}, строки {r.start_line}–{r.end_line}", f"  > {r.quote}"]
    if state.llm_events:
        L += ["", "## Маршрутизация модели", ""] + [f"- {e['provider']} / {e['model']}: {e['status']}" for e in state.llm_events]
    if state.improved_requirements:
        L += ["## Улучшенные требования", ""]
        for k, v in state.improved_requirements.items():
            if k != "__new__":
                L.append(f"- **{k}:** {v}")
        if state.improved_requirements.get("__new__"):
            L += ["", "**Новые требования:**", state.improved_requirements["__new__"]]
    if state.decisions:
        L += ["", "## Ответы заказчика (не доказательство устранения замечаний)", ""]
        for d in state.decisions:
            L += [f"- {d['question_id']}: {d['question']}", f"  Ответ: {d['answer']}"]
    L += ["", "## Проекты тест-кейсов (не выполнены)", ""]
    for t in state.tests:
        L += [f"- **{t.id} · {t.status} · {t.requirement_id or 'пробел ТЗ'}**: {t.scenario}", f"  Ожидается: {t.expected}"]
    L += ["", "## Журнал работы агентов", ""] + [f"- {t}" for t in state.trace]
    return "\n".join(L)
