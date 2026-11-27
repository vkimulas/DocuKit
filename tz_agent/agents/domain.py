"""FintechDomainAgent — «эксперт банка»: безопасность, ПДн, ПОД/ФТ, платежи, SLA, регуляторика РК."""
from __future__ import annotations

import re

from ..knowledge.checklist import FINTECH_CHECKS, FINTECH_TOPICS, has_kw
from ..models import AnalysisState, Issue, SectionScore, Severity
from .base import BaseAgent


# Each group must be present; this is a conservative heuristic, not certification.
DETAILS = {
    "auth": [r"otp|mfa|2fa|биометри|парол|двухфактор", r"вход|операци|роль|сесси"],
    "pd": [r"иин|биометри|фио|телефон|паспорт", r"согласи|основани", r"хранен|локализац|удален|удалени"],
    "encryption": [r"tls\s*1\.[23]|https", r"aes[- ]?256|шифрован\w* при хранен|шифрован\w* данных на диск"],
    "aml": [r"kyc|идентификац", r"санкцион|aml|под/фт", r"сервис|ответствен|провер"],
    "antifraud": [r"лимит|скоринг|правил", r"блокир|отклон|провер|уведом"],
    "availability": [r"\d+(?:[,.]\d+)?\s*%", r"месяц|год|сутки|период"],
    "performance": [r"\d+\s*(?:мс|ms|сек|с\b)", r"\d+\s*(?:rps|tps|пользовател|запрос|транзакц)"],
    "audit": [r"действи|операци|событи|вход", r"\d+\s*(?:дн|месяц|год|лет|сут)", r"доступ|роль|администратор"],
    "integrations": [r"api|шлюз|абс|сервис", r"таймаут|ошиб|повтор|контракт"],
    "acceptance": [r"ожидаем|результат|критери", r"\d|сценари|успеш|отказ"],
    "languages": [r"казахск|русск|английск|қазақ"],
    "currency": [r"kzt|тенге|usd|eur", r"округлен|округлени|точност|тиын"],
    "backup": [r"rpo|точк\w* восстановлен", r"rto|время восстановлен", r"\d"],
    "idempotency": [r"идемпотент|дедупликац|уникальн\w* идентификатор", r"повтор|таймаут|дубликат", r"один раз|не (?:привод|списыва|созда)|без повторн|исключ"]
}

class FintechDomainAgent(BaseAgent):
    name = "domain"
    role = "Финтех-экспертиза и регуляторика РК"

    def run_rules(self, state: AnalysisState) -> None:
        body = state.raw_text.lower()
        covered = 0
        payment = bool(re.search(r"\b(?:перевод|плат[её]ж|списани|транзакц|эквайринг|payment)", body))
        applicable = [c for c in FINTECH_CHECKS if c[0] not in {"idempotency", "currency", "antifraud"} or payment or has_kw(body, c[1])]
        state.log(f"[domain] применено проверок: {len(applicable)}/{len(FINTECH_CHECKS)}; платёжные темы: {payment}")
        for key, kws, question, why, sev, ref, _opts in applicable:
            matching = [r for r in state.requirements if has_kw(r.text.lower(), kws)]
            positive = [r for r in matching if not re.search(r"не (?:предусмотр|реализ|требу|использ)|отсутств|необходимость уточнить|tbd", r.text, re.I)]
            if key == 'integrations':
                specific=[r for r in positive if re.search(r'интеграц|шлюз|абс|процессинг',r.text,re.I)]
                if specific: positive=specific
                if positive and re.search(r'абс|шлюз|процессинг|\bПЦ\b',positive[0].text,re.I):
                    question='Каковы контракт, таймауты, обработка ошибок и правила повторов для уже перечисленных интеграций?'
            if positive:
                # A mention is not proof of sufficient coverage. This is a transparent heuristic.
                concrete = positive if all(re.search(pattern, " ".join(r.text for r in positive), re.I) for pattern in DETAILS.get(key, [r"\d"])) else []
                covered += 1 if concrete else 0.5
                if concrete:
                    continue
                state.add_issue(Issue(agent=self.name, category=f"domain:{key}", severity=Severity(sev),
                    title=f"Тема требует конкретизации: {FINTECH_TOPICS.get(key, key)}", description=why,
                    location=positive[0].id, evidence=positive[0].text, standard_ref=ref, suggestion=question))
                continue
            if has_kw(body, kws) and not matching:
                covered += 0.25
            state.add_issue(Issue(
                agent=self.name, category=f"domain:{key}", severity=Severity(sev),
                title=f"Не раскрыта тема: {FINTECH_TOPICS.get(key, key)}",
                description=why, standard_ref=ref, suggestion=question))
        state.scores.append(SectionScore(name="Финтех-покрытие", score=round(100 * covered / max(1, len(applicable)), 1)))

    def run_llm(self, state: AnalysisState) -> None:
        if len(state.raw_text)>18000:
            state.log("[domain] LLM-проход пропущен: длинный документ; правила проверили полный текст")
            return
        data = self.llm.chat_json(
            "Ты — архитектор и риск-менеджер казахстанского банка (BCC). Знаешь требования АРРФР к ИБ, "
            "закон РК о персональных данных, ПОД/ФТ, PCI DSS, практику платёжных продуктов.",
            f"ТЗ проекта:\n{state.raw_text}\n\n"
            "Найди до 5 доменных рисков, специфичных именно для ЭТОГО продукта (не общие слова), которые ТЗ не "
            "покрывает или покрывает неверно. Формат: [{\"title\": \"...\", \"description\": \"...\", "
            "\"severity\": \"critical|major|minor\", \"question\": \"уточняющий вопрос заказчику\", "
            "\"standard_ref\": \"...\"}]")
        for it in data if isinstance(data, list) else []:
            state.add_issue(Issue(
                agent=self.name + "+llm", category="domain:llm", severity=Severity(it.get("severity", "major")),
                title=it.get("title", ""), description=it.get("description", ""),
                suggestion=it.get("question"), standard_ref="Справочная гипотеза LLM; требует проверки"))
