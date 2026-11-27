"""Contest reviewer (v0.15): structured, independently checked second pass.

The reviewer answers per finding with separate fields; `reconcile` then enforces
consistency in code, e.g. a finding cannot be `confirmed` if the reviewer itself says
the semantic claim is invalid, and severity is never raised on incomplete evidence.
Disputed findings get a second opinion from a *different* model when one is configured;
a repeated answer of the same model is never presented as independent confirmation.
"""
from __future__ import annotations

import re

from .llm import LLMError

VERDICTS = ('confirmed', 'rejected', 'needs_review', 'insufficient_context', 'duplicate')
SEVERITIES = ('critical', 'major', 'minor')
ORDER = {'critical': 0, 'major': 1, 'minor': 2}
CONFLICTS = ('contradiction', 'interface_semantics', 'unresolved_rule_precedence')
RID = re.compile(r'REQ-\d+')
SELF_REFUTING = re.compile(
    r'не\s+является\s+(?:дефект|ошибк|нарушени|противореч)|(?:уже|явно|прямо)\s+(?:дан|описан|определ|указан|задан|приведен|раскрыт)|'
    r'определени\w*[^.]{0,40}\b(?:дан[оа]?|приведен\w*|есть)\b|ошибочн|некорректно\s+(?:утвержд|заявл)|не\s+подтвержда|'
    r'разрешен\w*\s+(?:в|другим)|информаци\w*\s+(?:есть|присутству)|не\s+требует\s+(?:исправ|уточн)', re.I)

PROMPT = (
    'Ты независимый рецензент замечаний к требованиям. Не доверяй выводам предыдущих агентов и проверь каждое замечание '
    'по шагам: 1) существуют ли указанные требования; 2) соответствуют ли цитаты указанным ID; 3) доказывают ли цитаты '
    'заявленный дефект; 4) применим ли критерий качества к уровню этого требования (бизнес-требование о назначении не обязано '
    'содержать технические детали, но функциональное требование к поведению системы должно быть проверяемым); 5) не разрешена '
    'ли проблема другим требованием из related или absence_hits; 6) для противоречий и конфликтов правил: явно ли в тексте '
    'задана область действия исключения, установлен ли приоритет правил, допускает ли общее ограничение исключения, можно ли '
    'выполнить оба требования одновременно, нужен ли выбор заказчика. Частное правило НЕ является исключением из общего '
    'автоматически: отклонить конфликт можно, только если исключение или разная область действия прямо написаны в тексте — '
    'тогда приведи дословную цитату в exception_quote или scope_quote. Если возможны две обоснованные интерпретации — '
    'needs_review с вопросом заказчику; 7) критичность оценивай по последствиям: невозможность однозначной реализации, '
    'невозможность объективного тестирования, нарушение бизнес-логики, финансовые последствия, безопасность, число '
    'затронутых требований; меняя критичность, объясни причину в severity_reason; 8) не дубль ли это другого замечания; '
    '9) согласован ли вердикт с твоим же объяснением: нельзя отклонять конфликт доводом, который его подтверждает '
    '(если в одной ситуации правила дают несовместимые результаты, это конфликт, даже если одно из них «логичнее»); '
    'не принимай бизнес-решение за заказчика. '
    'Верни JSON массив, по одному объекту на каждый issue_id: {issue_id, verdict: confirmed|rejected|needs_review|'
    'insufficient_context|duplicate, evidence_valid: bool, semantic_claim_valid: bool, context_checked: bool, '
    'contradicting_requirement_ids: [ID требований, которые опровергают или разрешают замечание], duplicate_of: '
    'ID замечания или "", exception_explicit: bool, exception_quote: "дословная цитата явного исключения или """, '
    'scope_differs: bool, scope_quote: "дословная цитата, показывающая разную область действия, или """, '
    'precedence_defined: bool, both_satisfiable: bool, customer_decision_needed: bool, '
    'conflict_analysis (только для противоречий, иначе null): {rule_a:{id, quote, outcome}, rule_b:{id, quote, outcome}, '
    'shared_scope: bool — есть ли ситуация, к которой применимы оба правила, scenario: конкретная ситуация пересечения, '
    'outcome — что требует правило в этой ситуации, compatible: bool — можно ли выполнить оба результата одновременно, '
    'resolution:{kind: exception|scope|precedence|none, quote: дословная цитата из документа, которая разрешает конфликт, или пусто}}. '
    'Цитата правила, которое само участвует в конфликте («даже если», «независимо от»), не разрешает конфликт: нужна '
    'формулировка, которая прямо задаёт исключение из другого правила, приоритет или иную область действия. '
    'severity_recommendation: critical|major|minor, severity_reason, explanation, required_clarification}. '
    'confirmed — только если цитаты верны, вывод следует из них и контекст проверен. Если информация есть в другом '
    'требовании — rejected или needs_review. Если данных недостаточно — insufficient_context.')

def _model(llm):
    ev = [e for e in getattr(llm, 'events', []) if e.get('status') in ('ok', 'salvaged')]
    return f"{ev[-1]['provider']}:{ev[-1]['model']}" if ev else None


def _quoted(quote, texts):
    from .evidence import normalize, MIN_QUOTE
    q = normalize(quote)
    return len(q) >= MIN_QUOTE and any(q in normalize(t) for t in texts.values())


RESOLVE = re.compile(r'кроме|за\s+исключением|не\s+распростран|не\s+применя|если\s+иное|исключени|приоритет|преимуществ|'
                     r'по\s+умолчанию|имеет\s+большую\s+силу|в\s+отличие\s+от', re.I)
SCOPE = re.compile(r'только\s+(?:для|при|к|в\s+случае)|распространя\w*\s+(?:на|только)|применя\w*\s+(?:к|только|для)|'
                   r'действу\w*\s+(?:для|только)|в\s+рамках|не\s+относится', re.I)
OVERRIDE_ONLY = re.compile(r'даже\s+если|независимо\s+от|вне\s+зависимости|в\s+любом\s+случае', re.I)


def _sides_texts(issue, texts):
    ids = list(dict.fromkeys(RID.findall(issue.location or '')))
    return [texts[i] for i in ids if i in texts]


def resolution_check(kind, quote, issue, texts):
    """Is a cited resolution real? Returns (valid, reason). Checked in code, not taken on the model's word."""
    from . import conflicts
    if kind not in ('exception', 'scope', 'precedence'):
        return False, 'разрешение конфликта не указано'
    if not _quoted(quote, texts):
        return False, 'цитата разрешения не найдена в тексте требований'
    if kind in ('exception', 'precedence'):
        if not RESOLVE.search(quote):
            if OVERRIDE_ONLY.search(quote):
                return False, 'цитата формулирует само правило «даже если/независимо от», а не его приоритет'
            return False, 'цитата не задаёт исключение или приоритет'
        return True, ''
    sides = _sides_texts(issue, texts)
    if len(sides) >= 2 and conflicts.different_scope(sides[0], sides[1]):
        return True, ''
    if SCOPE.search(quote):
        return True, ''
    return False, 'разная область действия не подтверждена: объект, операция, субъект и период совпадают'


def analysis_of(item):
    """Structured conflict analysis; the v0.14 flat fields are accepted as a fallback."""
    ca = item.get('conflict_analysis') if isinstance(item.get('conflict_analysis'), dict) else {}
    res = ca.get('resolution') if isinstance(ca.get('resolution'), dict) else {}
    kind, quote = res.get('kind'), str(res.get('quote') or '')
    if kind not in ('exception', 'scope', 'precedence'):
        if item.get('exception_explicit') is True and item.get('exception_quote'):
            kind, quote = 'exception', str(item['exception_quote'])
        elif item.get('scope_differs') is True and item.get('scope_quote'):
            kind, quote = 'scope', str(item['scope_quote'])
        elif item.get('precedence_defined') is True and item.get('exception_quote'):
            kind, quote = 'precedence', str(item['exception_quote'])
        else:
            kind = 'none'
    shared = ca.get('shared_scope') if isinstance(ca.get('shared_scope'), bool) else None
    if isinstance(ca.get('compatible'), bool):
        compatible = ca['compatible']
    elif isinstance(item.get('both_satisfiable'), bool):
        compatible = item['both_satisfiable']
    else:
        compatible = None
    sides = []
    for key in ('rule_a', 'rule_b'):
        r = ca.get(key) if isinstance(ca.get(key), dict) else {}
        sides.append({'id': str(r.get('id') or ''), 'quote': str(r.get('quote') or '')[:300],
                      'outcome': str(r.get('outcome') or '')[:300]})
    return {'shared_scope': shared, 'compatible': compatible, 'scenario': str(ca.get('scenario') or '')[:400],
            'sides': sides, 'resolution': {'kind': kind, 'quote': quote[:300]}}


def evidence_gate(issue, texts):
    """Mandatory programmatic barrier: the highest verdict the evidence allows (confirmed or needs_review)."""
    from .evidence import normalize
    if issue.evidence_source == 'ids_only':
        return 'needs_review', 'нет дословной цитаты модели — подтверждение невозможно'
    rids = list(dict.fromkeys(RID.findall(issue.location or '')))
    if any(r not in texts for r in rids):
        return 'needs_review', 'ссылка на неизвестный ID'
    for e in issue.evidence_items:
        if e.get('id') not in texts or normalize(e.get('quote')) not in normalize(texts[e['id']]):
            return 'needs_review', f"цитата не совпадает с текстом {e.get('id')}"
    if issue.category in CONFLICTS:
        sides = {e['id'] for e in issue.evidence_items} if issue.evidence_items else set(rids)
        if len(sides) < 2:
            return 'needs_review', 'нет доказательства для каждой стороны противоречия'
        from .evidence import side_problems
        bad = side_problems(issue, texts)
        if bad:
            return 'needs_review', bad
    if issue.absence is not None:
        terms = [t for t in (issue.absence.get('search_terms') or []) if isinstance(t, str) and t.strip()]
        if not terms and not str(issue.absence.get('missing') or '').strip():
            return 'needs_review', 'для замечания об отсутствии не задан предмет поиска'
    return 'confirmed', ''


def reconcile(item, issue, issue_ids, has_hits, texts=None, floor=None):
    """Normalise one reviewer answer and enforce field consistency. Returns review dict."""
    notes = []
    texts = texts or {}
    verdict = item.get('verdict') if item.get('verdict') in VERDICTS else 'needs_review'
    if verdict != item.get('verdict'):
        notes.append('неизвестный вердикт -> needs_review')
    ev, sem, ctx = item.get('evidence_valid'), item.get('semantic_claim_valid'), item.get('context_checked')
    contra = [x for x in item.get('contradicting_requirement_ids') or [] if isinstance(x, str) and RID.fullmatch(x)]
    dup = item.get('duplicate_of') if isinstance(item.get('duplicate_of'), str) else ''
    explanation = str(item.get('explanation') or '')[:1200]
    unresolved = False
    if verdict == 'confirmed':
        if ev is False or sem is False:
            verdict = 'rejected'
            notes.append('рецензент сам признал цитаты или вывод неверными -> rejected')
        elif ev is not True or sem is not True:
            verdict = 'needs_review'
            notes.append('не подтверждены цитаты или смысл -> needs_review')
        elif ctx is not True and (has_hits or issue.category == 'incomplete'):
            verdict = 'needs_review'
            notes.append('контекст не проверен для замечания об отсутствии информации -> needs_review')
        elif contra and issue.category not in CONFLICTS:
            verdict = 'needs_review'
            notes.append('рецензент указал требования, которые разрешают проблему -> needs_review')
        elif SELF_REFUTING.search(explanation):
            verdict = 'needs_review'
            notes.append('объяснение рецензента опровергает замечание -> needs_review')
    elif verdict == 'rejected' and issue.category in CONFLICTS:
        ana = analysis_of(item)
        res_ok, res_why = resolution_check(ana['resolution']['kind'], ana['resolution']['quote'], issue, texts)
        proof = issue.proof or {}
        self_confirms = ana['shared_scope'] is True and ana['compatible'] is False
        if res_ok and self_confirms and ana['resolution']['kind'] == 'scope':
            res_ok, res_why = False, 'рецензент сам указал общую область действия, но ссылается на разную область'
        if not res_ok:
            note = ('рецензент сам показал несовместимые результаты в общей ситуации; ' if self_confirms else '') + \
                f'отклонение без доказанного разрешения ({res_why})'
            if proof.get('incompatible') is True:
                verdict = 'confirmed'
                notes.append(note + ' -> confirmed по детерминированной проверке несовместимости')
                sem = True
                if ev is None:
                    ev = True
            else:
                verdict, unresolved = 'needs_review', True
                notes.append(note + ': приоритет правил не определён, нужна позиция заказчика -> needs_review')
    elif verdict == 'rejected' and ev is True and sem is True and not contra:
        verdict = 'needs_review'
        notes.append('отклонено при верных цитатах и выводе без опровергающих требований -> needs_review')
    elif verdict == 'duplicate' and (not dup or dup == issue.id or dup not in issue_ids):
        verdict = 'needs_review'
        notes.append('дубль без существующего duplicate_of -> needs_review')
    gate, why = evidence_gate(issue, texts) if texts else ('confirmed', '')
    if verdict == 'confirmed' and issue.category in CONFLICTS:
        ana = analysis_of(item)
        if ana['compatible'] is True and ana['shared_scope'] is not False and not (issue.proof or {}).get('incompatible'):
            verdict = 'needs_review'
            notes.append('рецензент подтверждает противоречие, но сам считает правила совместимыми -> needs_review')
    if verdict == 'confirmed' and gate != 'confirmed':
        verdict = 'needs_review'
        notes.append('программный барьер доказательств: ' + why)
    if issue.category in CONFLICTS and verdict == 'needs_review' and item.get('precedence_defined') is not True:
        unresolved = unresolved or item.get('customer_decision_needed') is True
    severity = issue.severity.value
    rec = item.get('severity_recommendation')
    reason = str(item.get('severity_reason') or '').strip()
    if rec in SEVERITIES and rec != severity:
        full = verdict == 'confirmed' and ev is True and ctx is True
        if not reason:
            notes.append(f'изменение критичности {severity} -> {rec} без обоснования не применено')
        elif ORDER[rec] > ORDER[severity] or full:
            severity = rec
        else:
            notes.append('повышение критичности без полной проверки не применено')
    if floor and ORDER[severity] > ORDER[floor]:
        notes.append(f'критичность не ниже {floor}: дефект делает невозможной объективную проверку требования к поведению системы')
        severity = floor
    return {'verdict': verdict, 'evidence_valid': ev, 'semantic_claim_valid': sem, 'context_checked': ctx,
            'contradicting_requirement_ids': contra, 'duplicate_of': dup or None, 'severity': severity,
            'severity_reason': reason, 'explanation': explanation,
            'required_clarification': str(item.get('required_clarification') or '')[:500],
            'exception_quote': item.get('exception_quote') or '', 'scope_quote': item.get('scope_quote') or '',
            'conflict_analysis': analysis_of(item) if issue.category in CONFLICTS else None,
            'unresolved_precedence': unresolved, 'adjustments': notes}


def _payload(issue, lookup, g):
    rids = list(dict.fromkeys(RID.findall(issue.location or '')))
    related = {}
    for r in rids:
        for n in g.neighbors(r, 3):
            if n not in rids:
                related[n] = lookup[n]
    return {'issue_id': issue.id, 'category': issue.category, 'severity': issue.severity.value, 'title': issue.title,
            'description': issue.description, 'requirements': {r: lookup[r] for r in rids if r in lookup},
            'evidence': [{'id': e['id'], 'quote': e['quote']} for e in issue.evidence_items]
            or [{'id': r, 'quote': lookup[r]} for r in rids if r in lookup and issue.evidence_source == 'rule'],
            'related': related, 'absence': issue.absence,
            'absence_hits': {r: lookup[r] for r in issue.absence_hits if r in lookup}}


def structural(issue, lookup):
    rids = RID.findall(issue.location or '')
    if not rids or any(r not in lookup for r in rids):
        return 'rejected', 'Указан несуществующий ID требования.'
    if issue.category in CONFLICTS and len(set(rids)) < 2:
        return 'rejected', 'Для противоречия нужны минимум два требования.'
    if issue.evidence_source == 'ids_only':
        return 'needs_review', 'Модель не привела проверяемую цитату; замечание остаётся кандидатом.'
    return None, ''


def run(state, g, llm, call, notify):
    lookup = {r.id: r.text for r in state.requirements}
    issue_ids = {i.id for i in state.issues}
    reviewed = 0
    for issue in state.issues:
        verdict, why = structural(issue, lookup)
        if verdict == 'rejected':
            issue.review = {'verdict': 'rejected', 'explanation': why, 'adjustments': ['структурная проверка'], 'model': 'rules'}
    pending = [i for i in state.issues if not i.review]
    if not getattr(llm, 'enabled', False):
        return reviewed
    by_id = {i.id: i for i in pending}

    def texts_of(issue):
        return {r: lookup[r] for r in dict.fromkeys(RID.findall(issue.location or '')) if r in lookup}

    def floor_of(issue):
        """Measurability defects of behaviour requirements cannot drop below major: they block objective testing."""
        from .dedupe import markers
        vague = issue.category == 'not_verifiable' or (issue.category == 'ambiguity' and markers(issue) & {'vague-speed', 'vague-quality'})
        kinds = {g.nodes[r]['kind'] for r in texts_of(issue) if r in g.nodes}
        return 'major' if vague and kinds & {'functional', 'nfr', 'api', 'acceptance'} else None

    def ask(batch, prefer=None, label='critic'):
        payload = {'issues': [_payload(i, lookup, g) for i in batch]}
        notify(llm, 'critic')
        data = call(llm, state, label, payload, PROMPT, prefer=prefer)
        model = _model(llm)
        out = {}
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict) and item.get('issue_id') in {i.id for i in batch} and item['issue_id'] not in out:
                    issue = by_id[item['issue_id']]
                    review = reconcile(item, issue, issue_ids, bool(issue.absence_hits), texts_of(issue), floor_of(issue))
                    review['model'] = model
                    out[item['issue_id']] = review
        return out

    reviews = {}
    queue = [pending[i:i + 6] for i in range(0, len(pending), 6)]
    depth = {}
    while queue:
        batch = queue.pop(0)
        got = ask(batch)
        reviews.update(got)
        missing = [i for i in batch if i.id not in got]
        key = tuple(i.id for i in missing)
        if missing and depth.get(key, 0) < 1 and len(missing) < len(batch) + 1:
            depth[key] = depth.get(key, 0) + 1
            if len(missing) > 1:
                mid = (len(missing) + 1) // 2
                queue += [missing[:mid], missing[mid:]]
            elif len(batch) > 1:
                queue.append(missing)
    # Second opinion from a different model for disputed or critical findings.
    models = list(dict.fromkeys(f'{p.name}:{p.model}' for p in getattr(llm, 'routes', [])))
    disputed = [by_id[k] for k, r in reviews.items()
                if r['verdict'] in ('needs_review', 'insufficient_context') or (r['verdict'] == 'confirmed' and r['severity'] == 'critical')
                or (r['verdict'] == 'rejected' and by_id[k].category in CONFLICTS)]   # rejected conflicts always get a second look
    asked_second = set()
    if len(models) > 1 and disputed:
        for batch in [disputed[i:i + 6] for i in range(0, min(len(disputed), 12), 6)]:
            asked_second |= {i.id for i in batch}
            first_models = {reviews[i.id]['model'] for i in batch}
            other = next((m for m in models if m not in first_models), None)
            if not other:
                continue
            second = ask(batch, prefer=other.split(':', 1)[1], label='critic-second')
            for iid, r2 in second.items():
                r1 = reviews[iid]
                if r2['model'] == r1['model']:
                    r1['adjustments'].append('второе мнение получено от той же модели — не считается независимым')
                    continue
                r1['second_opinion'] = {'model': r2['model'], 'verdict': r2['verdict'], 'explanation': r2['explanation']}
                if r1['verdict'] == r2['verdict'] and r1['verdict'] in ('confirmed', 'rejected'):
                    r1['independent'] = True
                elif r1['verdict'] != r2['verdict']:
                    r1['adjustments'].append(f"модели разошлись ({r1['verdict']} / {r2['verdict']}) -> needs_review")
                    r1['verdict'] = 'needs_review'
    # A single unconfirmed reviewer answer cannot remove a conflict proven by a deterministic detector.
    for iid, r in reviews.items():
        issue = by_id[iid]
        if issue.category in CONFLICTS and issue.proof and r['verdict'] == 'rejected' and not r.get('independent'):
            if iid not in asked_second:
                why = 'вторая модель не настроена или недоступна'
            elif 'second_opinion' not in r:
                why = 'вторая модель не ответила'
            else:
                why = 'второе мнение не подтвердило отклонение'
            r['adjustments'].append(f'отклонение детерминированного конфликта одной моделью не принято ({why}) -> needs_review')
            r['verdict'] = 'needs_review'
            r['unresolved_precedence'] = r.get('unresolved_precedence') or issue.proof.get('type') == 'precedence'
    participated = sorted({r['model'] for r in reviews.values() if r.get('model')} |
                          {r['second_opinion']['model'] for r in reviews.values() if r.get('second_opinion')})
    state.diagnostics['review_models'] = {'available': models, 'participated': participated}
    for iid, r in reviews.items():
        issue = by_id[iid]
        r.setdefault('independent', bool(issue.origin_model and r.get('model') and r['model'] != issue.origin_model))
        if r['severity'] != issue.severity.value:
            r['adjustments'].append(f"критичность {issue.severity.value} -> {r['severity']}")
            from .models import Severity
            issue.severity = Severity(r['severity'])
        issue.review = r
        reviewed += 1
    for issue in state.issues:
        if issue.review is None:
            verdict, why = structural(issue, lookup)
            issue.review = None if verdict is None else {'verdict': verdict, 'explanation': why, 'adjustments': [], 'model': 'rules'}
    return reviewed
