"""ConsistencyAgent — противоречия, дубли, неопределённые термины и аббревиатуры."""
from __future__ import annotations

import re
from difflib import SequenceMatcher

from ..models import AnalysisState, Issue, SectionScore, Severity
from .base import BaseAgent
from ..batching import batches

# метрика -> регэксп, извлекающий число
METRICS = {
    "время отклика": re.compile(r"(?:отклик|ответ)[^\n]{0,40}?(\d+[,.]?\d*)\s*(мс|ms|сек|с\b|секунд)", re.I),
    "доступность": re.compile(r"(?:доступност|sla|uptime)[^.\n]{0,30}?(\d{2}[,.]\d+)\s*%", re.I),
    "пользователи": re.compile(r"(\d[\d\s]{0,9})\s*(?:одновременн\w*\s*)?пользовател", re.I),
}
KNOWN_ABBR = {"ТЗ", "API", "ИИН", "БИН", "РК", "ПО", "ИБ", "SMS", "OTP", "PDF", "KZT", "USD", "SLA", "UI", "UX",
              "АБС", "ПДн", "ЭЦП", "ГОСТ", "ISO", "IEEE", "IT", "ИТ", "ID", "QR", "MVP", "JSON", "REST", "HTTP",
              "HTTPS", "TLS", "AES", "PCI", "DSS", "АРРФР", "AML", "KYC", "ФЛ", "ЮЛ", "ИП", "РФ", "МФА", "MFA", "АО", "ТОО", "IBAN", "P2P", "SDK", "CRM", "GET", "PUT", "POST", "PATCH", "DELETE", "HEAD", "OPTIONS", "TRACE", "CONNECT"}


def _num(s: str) -> float:
    return float(s.replace(" ", "").replace(",", "."))


class ConsistencyAgent(BaseAgent):
    name = "consistency"
    role = "Непротиворечивость и единая терминология"

    def run_rules(self, state: AnalysisState) -> None:
        start = len(state.issues)
        text = state.raw_text
        # Compare intervals within the same explicit scope. Different explicit scopes are not a conflict.
        from itertools import combinations
        upper = re.compile(r"не более|не превыш\w*|\bдо\s+|≤|<=", re.I)
        lower = re.compile(r"не менее|не ниже|≥|>=|\bот\s+", re.I)
        for metric, rx in METRICS.items():
            points=[]
            for r in state.requirements:
                for m in rx.finditer(r.text):
                    try: v=_num(m.group(1))
                    except ValueError: continue
                    if m.lastindex>=2 and m.group(2).lower() in ("мс","ms"): v/=1000
                    before=r.text[max(0,m.start(1)-35):m.start(1)]
                    scope=re.search(r"\b(?:для|при)\s+([^.;]+)",r.text[m.end():],re.I)
                    scope=' '.join(scope.group(0).casefold().split()) if scope else ''
                    subject=r.text[:m.start(1)].casefold()
                    subject=re.sub(r'^\s*(?:[-*•–]\s*|(?:[a-zа-яё]+[-_]\d+)[.:]?\s*)','',subject)
                    subject=re.sub(r'\b(?:не\s+более|не\s+менее|не\s+ниже|не\s+превыш\w*|долж\w*|составля\w*|равн\w*|до|от)\b|[≤≥<>=]',' ',subject)
                    subject=' '.join(subject.split())
                    scope=(subject,scope,r.section_id)
                    lo,hi=(-float('inf'),v) if upper.search(before) else ((v,float('inf')) if lower.search(before) else (v,v))
                    points.append((r,lo,hi,scope))
            for (a,lo1,hi1,s1),(b,lo2,hi2,s2) in combinations(points,2):
                if a.id==b.id or s1!=s2 or max(lo1,lo2)<=min(hi1,hi2): continue
                state.add_issue(Issue(agent=self.name,category="contradiction",severity=Severity.critical,
                    title=f"Возможное противоречие: {metric}",description="Числовые интервалы не пересекаются при одинаковой области действия. Проверьте условия и исключения.",
                    evidence_quotes=[a.text,b.text],location=f"{a.id}, {b.id}",suggestion="Согласуйте диапазон и область действия.",standard_ref="ISO/IEC/IEEE 29148: Consistent"))
                # Every incompatible pair is a candidate; bounded input size.
                if len(state.issues)>500:
                    state.log("[consistency] Лимит 500 числовых конфликтов; дальнейшие кандидаты не проверены полностью")
                    break
        permissions = {}
        for r in state.requirements:
            m = re.search(r"^(.{2,80}?)\s+(не\s+)?(?:должен|должна|должны|может|могут)\s+(не\s+)?(.+?)[.!;]?$", r.text, re.I)
            if not m: continue
            key = (m.group(1).casefold().strip(), ' '.join(m.group(4).casefold().split()))
            neg = bool(m.group(2)) ^ bool(m.group(3))
            other = permissions.get((key,not neg))
            if other:
                state.add_issue(Issue(agent=self.name, category="contradiction", severity=Severity.critical,
                    title="Возможный конфликт разрешения и запрета", description="Один субъект одновременно может/должен и не может/не должен выполнять одно действие. Проверьте условия и исключения.", location=f"{other.id}, {r.id}", evidence_quotes=[other.text,r.text], suggestion="Согласуйте правило доступа и область его действия."))
            permissions[(key,neg)] = r
        # Exact duplicates across the entire document; group once per normalized text.
        reqs = state.requirements
        from collections import defaultdict
        exact=defaultdict(list)
        for r in reqs: exact[' '.join(r.text.casefold().split())].append(r)
        for group in exact.values():
            if len(group)<2:continue
            state.add_issue(Issue(agent=self.name,category="duplicate",severity=Severity.minor,title="Дублирующиеся требования",description="Одинаковые требования — риск рассинхронизации при правках.",location=", ".join(r.id for r in group),evidence=group[0].text,suggestion="Объедините в одно требование."))
        # Near duplicates only when numbers and polarity are identical. Candidate window is bounded.
        reps=[g[0] for g in exact.values()]; seen=set()
        for i,a in enumerate(reps):
            al=a.text.casefold()
            if len(al)<=30:continue
            for b in reps[i+1:i+60]:
                bl=b.text.casefold()
                if re.findall(r'\d+(?:[.,]\d+)?',al)!=re.findall(r'\d+(?:[.,]\d+)?',bl):continue
                if bool(re.search(r'\bне\b',al))!=bool(re.search(r'\bне\b',bl)):continue
                if SequenceMatcher(None,al,bl).ratio()>0.85 and b.id not in seen:
                    seen.add(b.id)
                    state.add_issue(Issue(agent=self.name,category="duplicate",severity=Severity.minor,title="Возможные дубли требований",description="Похожие формулировки; проверьте различия контекста.",location=f"{a.id}, {b.id}",evidence_quotes=[a.text,b.text],suggestion="Проверьте необходимость обоих требований."))
        state.log("[consistency] точные дубли по всему документу; близкие формулировки в окне 59 соседних уникальных пунктов")
        # 3. неопределённые аббревиатуры
        abbrs = set(re.findall(r"\b[A-ZА-ЯЁ]{2,6}\b", text)) - KNOWN_ABBR
        glossary = next((s.text for s in state.sections if re.search(r"глоссари|термин|сокращ", s.title, re.I)), "")
        undefined = sorted(a for a in abbrs if a not in glossary and not re.search(rf"{a}\s*[—–-]|\({a}\)", text))
        if undefined:
            state.add_issue(Issue(
                agent=self.name, category="terminology", severity=Severity.minor,
                title="Аббревиатуры без расшифровки", description="Термины не определены — разные участники поймут их по-разному.",
                evidence_quotes=undefined[:15], standard_ref="ISO/IEC/IEEE 29148: Definitions",
                suggestion="Добавьте глоссарий с расшифровкой всех сокращений."))
        affected = {rid for i in state.issues[start:] if i.category=="contradiction" for rid in re.findall(r"REQ-\d+",i.location or "")}
        duplicates = {rid for i in state.issues[start:] if i.category=="duplicate" for rid in re.findall(r"REQ-\d+",i.location or "")}
        n=max(1,len(reqs))
        state.scores.append(SectionScore(name="Непротиворечивость",score=round(max(0,100-80*len(affected)/n-15*len(duplicates)/n-5*bool(undefined)),1)))

    def run_llm(self, state: AnalysisState) -> None:
        checked=0
        for group in batches(state.requirements,30):
            data = self.llm.chat_json(
            "Ты — QA-аналитик. Ищешь логические противоречия между требованиями: взаимоисключающие условия, "
            "конфликт ролей и прав, несовместимые сроки/значения, сценарии без обработки ошибок.",
            f"Требования:\n{self.reqs_block(state.model_copy(update={'requirements':group}))}\n\nФормат: [{{\"req_ids\": \"REQ-001, REQ-014\", "
            "\"title\": \"...\", \"description\": \"...\", \"severity\": \"critical|major|minor\", \"suggestion\": \"...\"}]. "
            "Только реальные противоречия; пустой список, если их нет.")
            if not isinstance(data,list): raise ValueError('Expected array')
            checked+=len(group)
            state.log(f"[consistency] LLM проверено: {checked}/{len(state.requirements)}; только внутри батчей; межбатчевые правила отдельно")
            allowed={r.id for r in group}
            for it in data:
                if not isinstance(it,dict) or not isinstance(it.get('req_ids'),str): continue
                ids=set(re.findall(r'REQ-\d+',it['req_ids']))
                if len(ids)<2 or not ids<=allowed: continue
                if it.get('severity') not in ('critical','major','minor') or not all(isinstance(it.get(k),str) and it[k].strip() for k in ('title','description')):continue
                if any(i.category=='contradiction' and set(re.findall(r'REQ-\d+',i.location or ''))==ids for i in state.issues):continue
                state.add_issue(Issue(agent=self.name+"+llm",category="contradiction",severity=Severity(it['severity']),title=it['title'],description=it['description'],location=it['req_ids'],suggestion=it.get('suggestion'),standard_ref="ISO/IEC/IEEE 29148: Consistent"))
