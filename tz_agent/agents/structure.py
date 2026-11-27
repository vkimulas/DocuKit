"""StructureAgent — проверяет полноту структуры ТЗ против эталона (ГОСТ 34.602-2020 + ISO 29148)."""
from __future__ import annotations

from ..knowledge.checklist import EXPECTED_SECTIONS, has_kw
from ..models import AnalysisState, Issue, SectionScore, Severity
from .base import BaseAgent


class StructureAgent(BaseAgent):
    name = "structure"
    role = "Проверка полноты разделов ТЗ"

    def run_rules(self, state: AnalysisState) -> None:
        titles = " | ".join(s.title.lower() for s in state.sections)
        body = state.raw_text.lower()
        found = 0.0
        for key, name, kws, sev, ref in EXPECTED_SECTIONS:
            in_title = has_kw(titles, kws)
            in_body = has_kw(body, kws)
            if in_title:
                found += 1
                # раздел есть, но пустой?
                sec = next((s for s in state.sections if s.title != state.title and has_kw(s.title.lower(), kws)), None)
                if sec is not None and len(sec.text.strip()) < 40:
                    found -= 0.5
                    state.add_issue(Issue(
                        agent=self.name, category="empty_section", severity=Severity.major,
                        title=f"Раздел «{sec.title}» практически пустой",
                        description="Заголовок есть, но содержания недостаточно для разработки.",
                        location=sec.title, standard_ref=ref,
                        suggestion=f"Заполните раздел «{name}» конкретными требованиями."))
                continue
            if in_body:
                found += 0.5
                state.add_issue(Issue(
                    agent=self.name, category=f"missing_section:{key}", severity=Severity.minor,
                    title=f"Нет отдельного раздела: {name}",
                    description="Тема упоминается в тексте, но не выделена в раздел — требования разбросаны и их легко пропустить.",
                    standard_ref=ref, suggestion=f"Выделите раздел «{name}»."))
            else:
                state.add_issue(Issue(
                    agent=self.name, category=f"missing_section:{key}", severity=Severity(sev),
                    title=f"Отсутствует раздел: {name}",
                    description="Тема не раскрыта в ТЗ вообще.",
                    standard_ref=ref, suggestion=f"Добавьте раздел «{name}»."))
        score = 100 * found / max(1, len(EXPECTED_SECTIONS))
        state.scores.append(SectionScore(name="Полнота структуры", score=round(score, 1)))

    def run_llm(self, state: AnalysisState) -> None:
        outline = "\n".join(f"{'  ' * (s.level - 1)}{s.title} ({len(s.text)} симв.)" for s in state.sections)
        data = self.llm.chat_json(
            "Ты — ведущий бизнес-аналитик банка. Оцени структуру технического задания финтех-проекта.",
            f"Оглавление ТЗ:\n{outline}\n\nНазови до 3 существенных структурных проблем, которые НЕ сводятся "
            f"к простому отсутствию стандартных разделов (например: требования смешаны с решениями, нет связи "
            f"целей с требованиями, нелогичный порядок). Формат: "
            f'[{{"title": "...", "description": "...", "severity": "major|minor", "suggestion": "..."}}]')
        for it in data if isinstance(data, list) else []:
            state.add_issue(Issue(agent=self.name + "+llm", category="structure",
                                  severity=Severity(it.get("severity", "minor")),
                                  title=it.get("title", ""), description=it.get("description", ""),
                                  suggestion=it.get("suggestion")))
