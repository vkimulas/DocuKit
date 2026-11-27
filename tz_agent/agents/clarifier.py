"""ClarificationAgent — главный агент по критерию «Уточнение» (25% оценки).

Превращает найденные замечания в короткий список уточняющих вопросов заказчику:
* каждый вопрос снимает конкретный риск (поле why) и связан с замечаниями (issue_ids);
* вопросы приоритизированы (1 — блокирует разработку), дедуплицированы и ограничены по количеству;
* у вопросов есть варианты ответа — заказчику проще ответить.
"""
from __future__ import annotations

import re

from ..config import settings
from ..knowledge.checklist import EXPECTED_SECTIONS, FINTECH_CHECKS
from ..llm import LLMError
from ..models import SEVERITY_WEIGHT, AnalysisState, Question, Severity
from .base import BaseAgent

# раздел -> тема доменного чек-листа, которая уже задаёт тот же вопрос
SECTION_TO_DOMAIN = {"security": "auth", "data": "pd", "acceptance": "acceptance", "nfr": "availability",
                     "integrations": "integrations"}
SECTION_QUESTIONS = {
    "goals": ("Какую бизнес-задачу решает проект и по каким метрикам (KPI) вы поймёте, что он успешен?",
              ["Рост числа клиентов", "Снижение затрат/времени процесса", "Новый доход", "Соответствие регулятору"]),
    "scope": ("Что точно входит в первый релиз (MVP), а что явно НЕ входит в рамки проекта?", []),
    "stakeholders": ("Какие роли пользователей есть в системе (клиент, оператор, администратор, проверяющий) и какие у них права?", []),
    "functional": ("Опишите 3–5 ключевых пользовательских сценариев от начала до конца: кто, что делает и какой результат получает.", []),
    "timeline": ("Какие сроки и этапы проекта, есть ли жёсткий дедлайн и бюджетные ограничения?", []),
    "ui": ("Есть ли макеты/дизайн-система банка и на каких платформах нужен интерфейс (web, iOS, Android)?",
           ["Web", "Мобильное приложение", "Web + мобильное"]),
    "risks": ("Какие известные риски, ограничения или допущения есть у проекта?", []),
    "glossary": ("Можете ли предоставить глоссарий используемых терминов и сокращений?", []),
    "general": ("Кто заказчик и исполнитель проекта, как называется система и на каком основании ведётся разработка?", []),
}


class ClarificationAgent(BaseAgent):
    name = "clarifier"
    role = "Генерация уточняющих вопросов"

    def run(self, state: AnalysisState) -> AnalysisState:
        questions = self._rule_questions(state)
        if self.llm.enabled:
            try:
                refined = self._llm_refine(state, questions)
                valid = {i.id: i for i in state.issues}
                for q in refined:
                    q.issue_ids = list(dict.fromkeys(x for x in q.issue_ids if x in valid))
                    q.priority = min(max(1, q.priority), 3)
                    if any(valid[x].severity == Severity.critical for x in q.issue_ids):
                        q.priority = 1
                refined = [q for q in refined if q.issue_ids and q.why.strip()]
                covered = {x for q in refined for x in q.issue_ids}
                questions = _dedupe(refined + [q for q in questions if not set(q.issue_ids) <= covered])
            except (LLMError, ValueError, TypeError, AttributeError, KeyError) as e:
                state.log(f"[{self.name}] LLM-проход пропущен: {type(e).__name__}")
        questions.sort(key=lambda q: q.priority)
        state.questions = _balanced(questions, settings.max_questions)
        for i, q in enumerate(state.questions, 1):
            q.id = f"Q{i}"
        state.log(f"[{self.name}] сформировано вопросов: {len(state.questions)} (из {len(questions)} кандидатов)")
        return state

    # ---------- правила ----------
    def _rule_questions(self, state: AnalysisState) -> list[Question]:
        qs: list[Question] = []
        domain_keys = {i.category.split(":", 1)[1] for i in state.issues if i.category.startswith("domain:")}
        checks = {c[0]: c for c in FINTECH_CHECKS}
        sections = {s[0]: s for s in EXPECTED_SECTIONS}

        for iss in sorted(state.issues, key=lambda i: -SEVERITY_WEIGHT[i.severity]):
            prio = 1 if iss.severity == Severity.critical else 2 if iss.severity == Severity.major else 3
            cat = iss.category
            if cat.startswith("domain:") and cat != "domain:llm":
                key = cat.split(":", 1)[1]
                _, _, q, why, _, _, opts = checks[key]
                qs.append(Question(text=q, why=why, issue_ids=[iss.id], priority=prio, options=opts))
            elif cat in ("domain:llm", "policy:potential_conflict") and iss.suggestion:
                qs.append(Question(text=iss.suggestion, why=iss.description, issue_ids=[iss.id], priority=prio))
            elif cat.startswith("missing_section:"):
                key = cat.split(":", 1)[1]
                if SECTION_TO_DOMAIN.get(key) in domain_keys:
                    continue
                if iss.severity == Severity.minor and key in ("ui", "risks", "glossary"):
                    continue
                text, opts = SECTION_QUESTIONS.get(key, (f"Что должно быть описано в разделе «{sections[key][1]}»?", []))
                qs.append(Question(text=text, why=f"В ТЗ не раскрыт раздел «{sections[key][1]}».",
                                   issue_ids=[iss.id], priority=prio, options=opts))
            elif cat in ("ambiguity", "not_verifiable") and iss.location:
                quote = _short(iss.evidence or "")
                qs.append(Question(
                    text=f"{iss.location}: «{quote}» — какое конкретное измеримое значение здесь имеется в виду?",
                    why=iss.description, issue_ids=[iss.id], priority=prio, options=_metric_options(iss.evidence or "")))
            elif cat == "incomplete" and iss.location:
                qs.append(Question(
                    text=f"{iss.location}: «{_short(iss.evidence or '')}» — перечислите полный список и укажите, обязательно ли это требование.",
                    why=iss.description, issue_ids=[iss.id], priority=prio, options=["Must", "Should", "Could", "Won't (не в этом релизе)"]))
            elif cat == "contradiction":
                qs.append(Question(
                    text=f"{iss.title}: {iss.evidence or iss.location}. Какое значение верное и к чему оно относится?",
                    why="Противоречивые требования невозможно одновременно выполнить и проверить.",
                    issue_ids=[iss.id], priority=1))
        covered={x for q in qs for x in q.issue_ids}
        for iss in state.issues:
            if iss.severity==Severity.critical and iss.id not in covered:
                qs.append(Question(text="Как следует уточнить требование: "+iss.title+"?",why=iss.description,issue_ids=[iss.id],priority=1))
        return _dedupe(qs)

    # ---------- LLM ----------
    def _llm_refine(self, state: AnalysisState, candidates: list[Question]) -> list[Question]:
        issues = [{"id": i.id, "severity": i.severity.value, "title": i.title, "where": i.location,
                   "evidence": _short(i.evidence or "", 160)} for i in sorted(state.issues,key=lambda x: ({"critical":0,"major":1,"minor":2}[x.severity.value],x.id))[:80]]
        cands = [{"text": q.text, "why": q.why, "issue_ids": q.issue_ids, "priority": q.priority} for q in candidates[:40]]
        data = self.llm.chat_json(
            "Ты — опытный бизнес-аналитик банка на встрече с заказчиком. Задаёшь минимум вопросов, "
            "которые снимают максимум рисков. Вопросы — конкретные, на языке бизнеса, по одному смыслу в вопросе, "
            "без жаргона; ссылаешься на пункт ТЗ, если вопрос про конкретное требование.",
            f"Найденные проблемы ТЗ:\n{self.dumps(issues)}\n\nЧерновые вопросы:\n{self.dumps(cands)}\n\n"
            f"Сформируй итоговый список не более {settings.max_questions} вопросов: объедини похожие, убери лишние, "
            "добавь важные недостающие, расставь приоритет (1 — без ответа нельзя начинать разработку, 2 — важно, "
            "3 — желательно), предложи 2–4 варианта ответа где уместно. "
            f"Язык: {settings.language}. Формат: [{{\"text\": \"...\", \"why\": \"какой риск снимает\", "
            "\"issue_ids\": [\"ISS-001\"], \"priority\": 1, \"options\": [\"...\"]}]")
        out = []
        for it in data if isinstance(data, list) else []:
            if it.get("text"):
                out.append(Question(text=it["text"], why=it.get("why", ""), issue_ids=it.get("issue_ids", []),
                                    priority=int(it.get("priority", 2)), options=it.get("options", [])))
        return out


def _balanced(qs: list[Question], n: int) -> list[Question]:
    """Смешиваем «глобальные» вопросы (пробелы в теме) и «локальные» (конкретный пункт ТЗ),
    чтобы заказчик видел, что агент читал его текст, а не только сверял чек-лист."""
    local = [q for q in qs if re.match(r"^(REQ-|Возможное противоречие)", q.text)]
    glob = [q for q in qs if q not in local]
    k_local = min(len(local), max(n * 2 // 5, n - len(glob)))
    picked = local[:k_local] + glob[: n - k_local]
    picked += [q for q in qs if q not in picked][: n - len(picked)]
    # Блокирующие вопросы никогда не вытесняются менее важными.
    critical = [q for q in qs if q.priority == 1]
    return (critical + [q for q in picked if q.priority != 1] + [q for q in qs if q.priority != 1 and q not in picked])[:n]


def _short(s: str, n: int = 110) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    return s if len(s) <= n else s[: n - 1] + "…"


def _metric_options(text: str) -> list[str]:
    low = text.lower()
    if re.search(r"отклик|быстр|скорост|время", low):
        return ["≤ 300 мс", "≤ 1 с", "≤ 3 с", "Другое (укажите)"]
    if re.search(r"надёжн|надежн|доступн", low):
        return ["99,5%", "99,9%", "99,95%"]
    if re.search(r"удобн|интуитивн|понятн", low):
        return ["≤ 3 шагов до цели", "SUS ≥ 80", "Юзабилити-тест на 5 пользователях"]
    return []


def _dedupe(qs: list[Question]) -> list[Question]:
    seen, out = {}, []
    for q in qs:
        key = re.sub(r"\W+", "", q.text.lower())[:70]
        if key in seen:
            old=seen[key]
            old.issue_ids=list(dict.fromkeys(old.issue_ids+q.issue_ids))
            old.priority=min(old.priority,q.priority)
            continue
        seen[key]=q
        out.append(q)
    return out
