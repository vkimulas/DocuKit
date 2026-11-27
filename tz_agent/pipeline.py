"""Contest analysis pipeline v0.13.

Stages (each with its own call budget, timing and token statistics):
  parser -> rules -> relation graph -> deterministic conflicts
  -> LLM global (compact registry) -> LLM individual (requirement + related context)
  -> LLM conflict pairs -> evidence/absence checks -> semantic de-duplication
  -> structured reviewer (+ second model for disputed items) -> matrix reconciliation.

Per requirement the pipeline records what was actually done (status pending, rules_only,
partial, complete, failed, cancelled) so the report can name every unchecked ID.
"""
from __future__ import annotations

import json
import math
import os
import re
import time

from . import conflicts, dedupe, evidence, graph as G, review
from .contest_core import CATS, CRITERIA, add, call, extract, interface_rules, notify, stopped
from .llm import LLMError
from .models import AnalysisState
from .parsing import guess_title
from .profile import P

PROMPT_VERSION = '0.15.0'
KINDS = ('defect', 'candidate', 'recommendation', 'question')
CONFLICTS = ('contradiction', 'interface_semantics', 'unresolved_rule_precedence')
def criteria_of(issue):
    """Quality properties a finding affects. A measurability defect is both an ambiguity and a verifiability defect."""
    from .dedupe import markers
    cat = issue.category
    out = {CATEGORY_CRITERION[cat]} if cat in CATEGORY_CRITERION else set()
    if cat == 'not_verifiable' or (cat == 'ambiguity' and markers(issue) & {'vague-speed', 'vague-quality'}):
        out |= {'unambiguous', 'verifiable'}
    return out


CATEGORY_CRITERION = {
    'ambiguity': 'unambiguous', 'terminology': 'unambiguous', 'no_actor': 'unambiguous', 'not_verifiable': 'verifiable',
    'incomplete': 'complete', 'not_atomic': 'singular', 'infeasible': 'feasible', 'solution_bias': 'appropriate',
    'contradiction': 'correct', 'interface_semantics': 'correct', 'duplicate': 'necessary', 'necessity': 'necessary',
    'traceability': 'traceable', 'broken_reference': 'traceable', 'unresolved_rule_precedence': 'correct',
}
INJECTION = re.compile(r'(?:игнорир\w*|забудь|ignore|disregard)\s+(?:все\s+|all\s+)?(?:предыдущ\w*|инструкц\w*|правил\w*|previous|prior|instructions)|'
                       r'system\s*prompt|системн\w+\s+промпт|верни\s+пуст\w+\s+(?:список|массив|json)|'
                       r'(?:ты|you)\s+(?:теперь|now)\s+(?:—\s*)?(?:другой|act\s+as)', re.I)

FINDING_FORMAT = (
    'Замечание: {ids:[ID], category:"' + '|'.join(sorted(CATS)) + '", severity:"critical|major|minor", '
    'kind:"defect|candidate|recommendation|question", title, description:"дефект и последствие", question:"вопрос заказчику", '
    'evidence:[{id, quote:"ДОСЛОВНЫЙ короткий фрагмент текста этого ID", explains:"как фрагмент доказывает дефект"}], '
    'absence:{missing, search_terms:[слова для поиска], why_needed} — только для замечаний об отсутствии информации}. '
    'Для противоречия — минимум два ID и цитата для КАЖДОЙ стороны. kind=defect только для доказанного цитатами дефекта; '
    'рекомендация (улучшение без нарушения свойства) — kind=recommendation. Не повторяй один дефект в нескольких '
    'замечаниях и не объединяй разные дефекты в одно. Пустой список допустим.')

CONTEXT_RULES = (
    'Учитывай связанный контекст (related) и разделы документа: прежде чем заявить, что информации нет, проверь, не описана '
    'ли она в другом требовании; отсутствие повторения информации в каждом пункте — не дефект. Не требуй технических '
    'деталей реализации от высокоуровневых бизнес-требований и описаний назначения, если их уровень этого не предполагает. '
    'Отсутствие описания реализации не является дефектом само по себе. Если требование содержит измеримые параметры '
    '(числа, единицы, процентили, интервал, нагрузку), не называй его непроверяемым. Различай доказанный дефект, кандидата, '
    'рекомендацию, вопрос и недостаток контекста (для последнего используй unknown в матрице, а не defect).')


COMPACT_RULES = ('Учитывай related: не заявляй об отсутствии информации, если она есть в другом пункте. Не требуй технических '
                 'деталей от целей и назначения. Требование с числами и метриками не называй непроверяемым. unknown — если не уверен.')
COMPACT_FORMAT = ('Замечание: {ids, category:"' + '|'.join(sorted(CATS)) + '", severity:"critical|major|minor", kind:"defect|candidate", '
                  'title, description, question, evidence:[{id, quote:"дословный фрагмент"}]}. Для противоречия — цитата каждой стороны.')
ACCEPTANCE_RULES = ('Критерий приёмки строй только из текста этого требования: не добавляй события, предусловия, ограничения, числа, '
                    'правила и результаты, которых в нём нет. Если требование противоречит другому, не давай acceptance.')


def _stage(diag, name, llm, t0, c0, k0):
    s = diag.setdefault(name, {'calls': 0, 'tokens': 0, 'seconds': 0.0})
    s['calls'] += getattr(llm, 'calls', 0) - c0
    s['tokens'] += getattr(llm, 'tokens', 0) - k0
    s['seconds'] = round(s['seconds'] + time.monotonic() - t0, 2)


def _ceiling(llm, value):
    if hasattr(llm, 'call_ceiling'):
        llm.call_ceiling = max(getattr(llm, 'calls', 0), min(getattr(llm, 'limit', 10 ** 9), value))


def _last_model(llm):
    ev = [e for e in getattr(llm, 'events', []) if e.get('status') in ('ok', 'salvaged')]
    return f"{ev[-1]['provider']}:{ev[-1]['model']}" if ev else None


def ingest(state, items, allowed, agent, g, lookup, model, stats=None):
    """Validate model findings: schema, verified quotes per side, absence search. Returns all_valid.

    stats (optional dict) receives accepted / rejected [(item, reason)] so a caller can tell a valid structure
    from a semantically complete answer and re-ask only the damaged elements.
    """
    if stats is not None:
        stats.update(accepted=0, rejected=[])

    def reject(x, why):
        if stats is not None:
            stats['rejected'].append((x, why))
    if not isinstance(items, list):
        return False
    valid = True
    for x in items:
        if not isinstance(x, dict):
            valid = False
            reject(x, 'элемент не объект')
            continue
        ids, cat, sev = x.get('ids'), x.get('category'), x.get('severity')
        if not isinstance(ids, list) or not ids or any(not isinstance(i, str) or i not in allowed for i in ids):
            valid = False
            reject(x, 'ID вне проверяемого набора: ' + ', '.join(map(str, ids if isinstance(ids, list) else [ids]))[:80])
            continue
        if (cat not in CATS or sev not in ('critical', 'major', 'minor')
                or not all(isinstance(x.get(k), str) and x[k].strip() for k in ('title', 'description'))):
            valid = False
            reject(x, 'нарушена схема замечания')
            continue
        ids = list(dict.fromkeys(ids))
        if cat in CONFLICTS + ('duplicate',) and len(ids) < 2:
            valid = False
            reject(x, 'противоречие с одним ID')
            continue
        items_ev = x.get('evidence')
        ok, problems = evidence.verify(items_ev, set(ids), lookup) if items_ev else ([], [])
        if items_ev and not ok:
            state.log(f'[{agent}] замечание «{str(x["title"])[:60]}» отклонено: ' + '; '.join(problems[:2]))
            reject(x, '; '.join(problems[:2]))
            continue
        if problems:
            state.log(f'[{agent}] часть цитат отклонена: ' + '; '.join(problems[:2]))
        if cat in CONFLICTS and len({e['id'] for e in ok}) < 2:
            state.log(f'[{agent}] противоречие {ids} отклонено: нет проверяемой цитаты для каждой стороны')
            reject(x, 'нет проверяемой цитаты для каждой стороны')
            continue
        if stats is not None:
            stats['accepted'] += 1
        kind = x.get('kind') if x.get('kind') in KINDS else 'candidate'
        absence = x.get('absence') if isinstance(x.get('absence'), dict) else None
        issue = add(state, cat, ids, str(x['title'])[:180], str(x['description'])[:1500], sev,
                    str(x.get('question') or '')[:500], agent, evidence_items=ok or None, kind=kind, model=model, absence=absence)
        if issue is not None and absence:
            issue.absence_hits = evidence.absence_search(g, absence, ids)
            if issue.absence_hits:
                state.log(f'[evidence] {issue.id}: «отсутствующая» информация, возможно, есть в {", ".join(issue.absence_hits)}')
    return valid


def cached_call(llm, state, label, payload, instr, prefer=None):
    """Checkpoint-aware call: a validated answer for the same prompt version, routes and payload is reused."""
    import json as _json
    key = None
    if getattr(llm, 'cache', None) is not None and hasattr(llm, 'cache_key'):
        key = llm.cache_key(PROMPT_VERSION + '|' + label + '|' + instr + '|' + (prefer or ''), _json.dumps(payload, ensure_ascii=False, sort_keys=True))
        data = llm.cached(key)
        if data is not None:
            return data, key
    return call(llm, state, label, payload, instr, prefer=prefer), key


def save(llm, key, data):
    if key and hasattr(llm, 'save_cache'):
        llm.save_cache(key, data)


def _verdict_ok(v, ids, lookup):
    if not isinstance(v, dict) or v.get('id') not in ids or v.get('testability') not in ('testable', 'needs_clarification'):
        return False
    if not isinstance(v.get('reason'), str) or not v['reason'].strip():
        return False
    c = v.get('criteria')
    return isinstance(c, dict) and set(c) == set(CRITERIA) and all(x in ('ok', 'defect', 'unknown', 'na') for x in c.values())


def analyze(text, llm, context=''):
    if not text.strip() or len(text) > P['max_chars']:
        raise ValueError('Пустой или слишком большой документ.')
    diag = {}
    t0, c0, k0 = time.monotonic(), getattr(llm, 'calls', 0), getattr(llm, 'tokens', 0)
    state = AnalysisState(raw_text=text, title=guess_title(text), mode='offline (rules)')
    notify(llm, 'parser')
    state.sections, state.requirements = extract(text)
    if len(state.requirements) > P['max_requirements']:
        raise ValueError('Слишком много требований.')
    state.log(f'[parser] {len(state.requirements)} требований/контрактных фрагментов, {len(state.sections)} разделов')
    injections = [ln.strip()[:160] for ln in text.splitlines() if INJECTION.search(ln)]
    if injections:
        state.log(f'[security] в документе {len(injections)} строк(и), похожих на инструкции для ИИ; они обрабатываются как данные')
    lookup = {r.id: r.text for r in state.requirements}
    titles = {s.id: s.title for s in state.sections}
    req_state = {r.id: {'status': 'rules_only', 'matrix': False, 'findings': False, 'relations': False,
                        'review': 'n/a', 'reason': 'модель не использовалась', 'model': None} for r in state.requirements}

    # Rules
    notify(llm, 'rules', total=len(state.requirements), checked=0)
    from .agents.consistency import ConsistencyAgent
    from .agents.quality import RequirementsQualityAgent
    from . import contest_rules
    RequirementsQualityAgent(llm).run_rules(state)
    ConsistencyAgent(llm).run_rules(state)
    interface_rules(state)
    contest_rules.run(state)
    for r in state.requirements:   # v0.8 rule: an undefined notification scenario
        if re.fullmatch(r'(?:[-*•]\s*)?(?:Система|Сервис|Приложение)\s+долж(?:на|ен|но)\s+отправлять уведомления[.!]?', r.text, re.I):
            if not any(x.id != r.id and re.search(r'уведомлен', x.text, re.I) for x in state.requirements):
                add(state, 'incomplete', [r.id], 'Не определён сценарий уведомления',
                    'Не указаны событие, получатель, канал или ожидаемый результат; проверить сценарий невозможно.',
                    'major', 'При каких событиях, кому и по какому каналу отправляется уведомление?')
    for i in state.issues:
        ids = re.findall(r'REQ-\d+', i.location or '')
        if ids and all(r in lookup for r in ids):
            i.evidence_quotes = [lookup[r] for r in dict.fromkeys(ids)]
            i.evidence_status = 'verified'
            i.evidence_source = 'rule'
        else:
            i.evidence_status = 'no_quote'
        if not i.provenance:
            i.provenance = [i.agent]
    g = G.build(state)
    det_pairs = conflicts.detect(state, g, add)
    state.log(f'[graph] связей: {len(g.edges)} (гипотезы, кроме подтверждённых), детерминированных противоречий: {len(det_pairs)}')
    _stage(diag, 'rules', llm, t0, c0, k0)

    registry = [{'id': r.id, 'section': titles.get(r.section_id, ''), 'text': r.text} for r in state.requirements]
    global_ok, pairs_checked, pairs = False, 0, []
    per = {}
    pair_state, global_groups = {}, []
    if llm.enabled and registry:
        n = len(registry)
        routes = getattr(llm, 'routes', []) or []
        local = bool(routes) and all(getattr(p, 'local', False) for p in routes[:1])
        if local:
            max_batch = max(1, min(12, int(os.getenv('LLM_BATCH_SIZE_LOCAL', '5'))))
            target = int(os.getenv('LLM_BATCH_CHARS_LOCAL', '2500'))
        else:
            max_batch = max(1, min(12, int(os.getenv('LLM_BATCH_SIZE', '10'))))
            target = int(os.getenv('LLM_BATCH_CHARS', '4500'))
        num_ctx = int(os.getenv('OLLAMA_NUM_CTX', '8192')) if local else None
        num_predict = int(os.getenv('OLLAMA_NUM_PREDICT', '0') or 0) if local else 0
        sizes = [len(r['text']) for r in registry]
        per_call = int(os.getenv('LLM_PAIRS_PER_CALL', '6' if local else '12'))
        pairs = [p for p in G.conflict_candidates(g, limit=int(os.getenv('LLM_CONFLICT_PAIRS', '20')))
                 if tuple(sorted(p)) not in det_pairs]
        for a_, b_ in det_pairs:
            pair_state[tuple(sorted((a_, b_)))] = {'a': a_, 'b': b_, 'status': 'deterministic', 'result': 'conflict', 'model': 'rules',
                                                   'reason': '', 'evidence': [], 'attempts': 0}
        for a_, b_ in pairs:
            pair_state[tuple(sorted((a_, b_)))] = {'a': a_, 'b': b_, 'status': 'pending', 'result': None, 'model': None,
                                                   'reason': 'ещё не проверялась', 'evidence': [], 'attempts': 0}
        limit = getattr(llm, 'limit', 10 ** 9)
        reserve_critic = max(2, math.ceil(n / 10))
        reserve_pairs = math.ceil(len(pairs) / max(1, per_call))
        reserve_individual = math.ceil(n / max_batch)
        global_attempts = max(1, min(6, int(os.getenv('LLM_GLOBAL_ATTEMPTS', '3'))))
        compact = local and os.getenv('LLM_LOCAL_COMPACT', '1') == '1'
        for r in req_state.values():
            r.update(status='pending', reason='не обработано')

        # ---- Global: adaptive budget, logical attempts separate from physical API attempts, optional split into groups.
        gi = ('Проверь набор требований целиком: противоречия между разделами, функциональностью и API, правилами и '
              'критериями приёмки, пропуски необходимых сценариев, терминологию, дубли. ' + (COMPACT_RULES if compact else CONTEXT_RULES) +
              ' Не повторяй замечания о расплывчатых словах в отдельных пунктах: их проверяет отдельный этап. '
              'Если в registry только часть документа, outside содержит связанные пункты из других частей. Верни JSON массив. '
              + (COMPACT_FORMAT if compact else FINDING_FORMAT))
        global_groups.append({'ids': [r['id'] for r in registry], 'status': 'pending', 'attempts': 0, 'model': None})

        def split_groups():
            """Two section-contiguous halves: each keeps whole sections together."""
            half, cur, out = n / 2, [], []
            for r in registry:
                if cur and len(cur) >= half and r['section'] != cur[-1]['section'] and len(out) == 0:
                    out.append(cur)
                    cur = []
                cur.append(r)
            out.append(cur)
            if len(out) == 1:
                out = [registry[:n // 2], registry[n // 2:]]
            return [{'ids': [r['id'] for r in grp], 'status': 'pending', 'attempts': 0, 'model': None} for grp in out if grp]

        def run_global(attempt_budget):
            nonlocal global_groups
            t0, c0, k0 = time.monotonic(), llm.calls, llm.tokens
            notify(llm, 'global', checked=sum(x['status'] == 'complete' for x in global_groups), total=len(global_groups))
            used = 0
            while used < attempt_budget and not stopped(llm):
                todo = [x for x in global_groups if x['status'] != 'complete']
                if not todo:
                    break
                for grp in todo:
                    if used >= attempt_budget or stopped(llm):
                        break
                    ids = set(grp['ids'])
                    reg = [r for r in registry if r['id'] in ids]
                    outside = {}
                    if len(ids) < n:
                        for rid in grp['ids']:
                            for nb in g.neighbors(rid, 3):
                                if nb not in ids and len(outside) < (6 if num_ctx else 12):
                                    outside[nb] = lookup[nb]
                    gp = {'outline': [s.title for s in state.sections], 'registry': reg, 'outside': outside,
                          'context': context[:1500] if num_ctx else context[:4000]}
                    grp['attempts'] += 1
                    used += 1
                    data, key = cached_call(llm, state, 'global', gp, gi if grp['attempts'] == 1 else gi + ' Строго JSON массив.')
                    partial = getattr(llm, 'last_partial', False)
                    if isinstance(data, list):
                        st = {}
                        ingest(state, data, ids | set(outside), 'global+llm', g, lookup, _last_model(llm), stats=st)
                        acc, rej = st['accepted'], st['rejected']
                        grp.update(request_ok=True, structure_ok=True, items=len(data), accepted=acc, rejected=len(rej))
                        # Semantic completeness: a structurally valid answer whose elements are mostly broken is not done.
                        if not partial and (not rej or acc >= len(rej)):
                            grp.update(status='complete', model=_last_model(llm))
                            if rej and used < attempt_budget and not stopped(llm):
                                used += 1
                                fix = {'registry': reg, 'outside': outside,
                                       'repair': [{'item': x if isinstance(x, dict) else str(x)[:300], 'reason': why} for x, why in rej[:6]]}
                                state.log(f'[global] повторно запрошены только повреждённые элементы: {len(rej)}')
                                data2, _ = cached_call(llm, state, 'global-repair', fix,
                                                       gi + ' Исправь только элементы из repair: используй ID только из registry/outside '
                                                       'и дословные цитаты; если элемент нельзя исправить, не возвращай его.')
                                st2 = {}
                                if isinstance(data2, list):
                                    ingest(state, data2, ids | set(outside), 'global+llm', g, lookup, _last_model(llm), stats=st2)
                                grp['repaired'] = st2.get('accepted', 0)
                            elif not rej:
                                save(llm, key, data)
                            continue
                        state.log(f'[global] ответ структурно верен, но отклонено {len(rej)} из {len(data)} элементов — '
                                  'смысловая задача не выполнена')
                    grp['status'] = 'failed'
                    # After two failed logical attempts on the whole set, split it into related groups.
                    if len(global_groups) == 1 and grp['attempts'] >= 2 and n > 6:
                        global_groups = split_groups()
                        state.log(f'[global] проверка набора разделена на {len(global_groups)} группы разделов')
                        break
            _stage(diag, 'global', llm, t0, c0, k0)

        # A local model with a small context window gets the set check in section-contiguous groups from the start:
        # a whole 50+ item registry does not fit into num_ctx together with the answer and only produces timeouts.
        if num_ctx:
            # ~2.6 characters per token for Russian text; instructions, schema, context and answer take the rest.
            budget_chars = max(2500, int(0.3 * num_ctx * 2.6) - 3000)
            weight = lambda r: len(json.dumps(r, ensure_ascii=False))
            if sum(weight(r) for r in registry) > budget_chars:
                groups, cur, size = [], [], 0
                for r in registry:
                    w = weight(r)
                    if cur and (size + w > budget_chars or (size + w > 0.7 * budget_chars and r['section'] != cur[-1]['section'])):
                        groups.append(cur)
                        cur, size = [], 0
                    cur.append(r)
                    size += w
                if cur:
                    groups.append(cur)
                global_groups = [{'ids': [r['id'] for r in grp], 'status': 'pending', 'attempts': 0, 'model': None} for grp in groups]
                state.log(f'[global] локальная модель: проверка набора разделена на {len(global_groups)} групп по размеру окна контекста')
        _ceiling(llm, max(llm.calls + len(global_groups), limit - reserve_individual - reserve_pairs - reserve_critic))
        run_global(global_attempts * len(global_groups) if len(global_groups) > 1 else global_attempts)

        # ---- Individual: requirement + related context; adaptive batches; context-size check for local models.
        t0, c0, k0 = time.monotonic(), llm.calls, llm.tokens
        _ceiling(llm, limit - reserve_critic - reserve_pairs)
        batches, cur, chars = [], [], 0
        for r, size in zip(registry, sizes):
            if cur and (len(cur) >= max_batch or chars + size > target):
                batches.append(cur)
                cur, chars = [], 0
            cur.append(r)
            chars += size
        if cur:
            batches.append(cur)
        instr = ('Проверь КАЖДЫЙ ID из requirements по свойствам ISO/IEC/IEEE 29148 (п. 5.2.5) и IEEE 830 (п. 4.3). '
                 + (COMPACT_RULES if compact else CONTEXT_RULES) + ' Сначала по одному verdict на каждый ID: {id, testability:"testable|needs_clarification", '
                 'reason (до 160 символов, только про этот ID), criteria: все 10 ключей ' + ', '.join(CRITERIA) +
                 ' со значениями ok|defect|unknown|na, acceptance:{given,when,then} только для testable}. ' + ACCEPTANCE_RULES +
                 ' Если в criteria есть defect, ему должно соответствовать замечание в findings или reason должен объяснять дефект. '
                 'Затем findings только по ID этого пакета. Формат {verdicts:[...], findings:[...]}. ' + (COMPACT_FORMAT if compact else FINDING_FORMAT))
        shrink = {'max': max_batch, 'timeouts': 0}

        def related_of(group):
            ids = {r['id'] for r in group}
            rel = {}
            for r in group:
                for nb in g.neighbors(r['id'], 2 if compact else 4):
                    if nb not in ids and len(rel) < (6 if compact else 14):
                        rel[nb] = lookup[nb]
            return rel

        def too_big(group, payload, text):
            if len(group) <= 1:
                return False
            if len(group) > shrink['max']:
                return True
            if num_ctx:
                est_in = (len(text) + len(json.dumps(payload, ensure_ascii=False)) + 1500) / 3
                est_out = 220 * len(group) + 300
                if est_in + est_out > 0.8 * num_ctx or (num_predict and est_out > num_predict):
                    state.log(f'[individual] пакет {len(group)} пунктов не помещается в контекст локальной модели — делится')
                    return True
            return False

        def process(group, depth=0, findings_only=False):
            if not group or stopped(llm):
                return
            ids = {r['id'] for r in group}
            payload = {'requirements': group, 'related': related_of(group), 'context': context[:2000]}
            text = instr
            if findings_only:
                payload['mode'] = 'findings_only'
                text = ('Оценки по этим ID уже получены. Верни только {findings:[...]} по ID из requirements. '
                        + (COMPACT_RULES if compact else CONTEXT_RULES) + ' ' + (COMPACT_FORMAT if compact else FINDING_FORMAT))
            if too_big(group, payload, text):
                mid = (len(group) + 1) // 2
                queue[:0] = [(group[:mid], depth, findings_only), (group[mid:], depth, findings_only)]
                return
            notify(llm, 'individual', checked=sum(s['matrix'] for s in req_state.values()), total=n, batch=len(group))
            before = len(getattr(llm, 'events', []))
            data, key = cached_call(llm, state, 'individual-findings' if findings_only else 'individual', payload,
                                    text + (' Повторная проверка недостающих ID.' if depth and not findings_only else ''))
            partial = getattr(llm, 'last_partial', False)
            if any('Timeout' in str(e.get('status')) for e in getattr(llm, 'events', [])[before:]):
                shrink['timeouts'] += 1
                shrink['max'] = max(1, min(shrink['max'], len(group)) // 2)
                state.log(f"[individual] таймаут модели: размер пакета уменьшен до {shrink['max']}")
            clean = not partial
            model = _last_model(llm)
            for rid in ids:
                if req_state[rid]['status'] == 'pending':
                    req_state[rid].update(status='failed', reason='нет корректного ответа модели')
            if not isinstance(data, dict):
                missing = [r for r in group if not req_state[r['id']]['matrix']] if not findings_only else group
            else:
                if not findings_only:
                    seen = set()
                    for v in data.get('verdicts') or []:
                        if _verdict_ok(v, ids, lookup) and v['id'] not in seen:
                            own = lookup[v['id']].casefold()
                            foreign = [m.group(1).casefold().strip() for m in re.finditer(r"[«'\"]([^«»'\"\n]{3,100})[»'\"]", v['reason'])]
                            if any(q and q not in own and any(q in lookup[o].casefold() for o in ids - {v['id']}) for q in foreign):
                                state.log('[individual] обоснование ссылается на текст другого ID: ' + v['id'])
                                continue
                            seen.add(v['id'])
                            per[v['id']] = v
                            req_state[v['id']].update(matrix=True, model=model, status='partial', reason='нет корректного списка замечаний')
                        elif isinstance(v, dict) and v.get('id') in ids:
                            clean = False
                            state.log('[individual] неполная матрица: ' + str(v.get('id')))
                ok = ingest(state, data.get('findings'), ids, 'individual+llm', g, lookup, model) and not partial
                if partial:
                    state.log('[individual] ответ модели восстановлен частично: сохранены полные элементы, недостающее запрошено повторно')
                if ok and clean:
                    save(llm, key, data)   # validated (possibly partial) batch: reusable checkpoint
                if ok:
                    for rid in ids:
                        if req_state[rid]['matrix']:
                            req_state[rid].update(findings=True, reason='')
                else:
                    state.log('[individual] неполный список замечаний; корректные оценки сохранены, замечания будут запрошены повторно')
                missing = [r for r in group if not req_state[r['id']]['matrix']] if not findings_only else \
                          [r for r in group if not req_state[r['id']]['findings']]
                if findings_only and ok:
                    missing = []
            if missing and depth < 2 and not stopped(llm):
                if not findings_only and all(req_state[r['id']]['matrix'] for r in group):
                    pass
                elif len(missing) > 1 and not findings_only:
                    mid = (len(missing) + 1) // 2
                    queue.extend([(missing[:mid], depth + 1, False), (missing[mid:], depth + 1, False)])
                else:
                    queue.append((missing, depth + 1, findings_only))
            gaps = [r for r in group if req_state[r['id']]['matrix'] and not req_state[r['id']]['findings']]
            if gaps and not findings_only and depth < 2:
                queue.append((gaps, depth + 1, True))

        queue = [(b, 0, False) for b in batches]
        while queue and not stopped(llm):
            group, depth, fo = queue.pop(0)
            process(group, depth, fo)
        for rid, s in req_state.items():
            if s['matrix'] and s['findings']:
                s['status'] = 'complete'
        _stage(diag, 'individual', llm, t0, c0, k0)

        # ---- Pairs: every selected pair is tracked; only unchecked pairs are retried, in smaller chunks.
        t0, c0, k0 = time.monotonic(), llm.calls, llm.tokens
        _ceiling(llm, limit - reserve_critic)
        reported = {tuple(sorted(re.findall(r'REQ-\d+', i.location or ''))) for i in state.issues if i.category in CONFLICTS}
        for k, rec in pair_state.items():
            if rec['status'] == 'pending' and k in reported:
                rec.update(status='checked', result='conflict', model='global/individual', reason='противоречие уже найдено другим этапом')
        notify(llm, 'conflicts', checked=0, total=len(pairs))

        def conf_call(llm_, state_, label, payload, instr, prefer=None):
            data, key = cached_call(llm_, state_, label, payload, instr, prefer)
            if not getattr(llm_, 'last_partial', False) and isinstance(data, list) and \
                    {x.get('pair') for x in data if isinstance(x, dict)} >= {p['pair'] for p in payload['pairs']}:
                save(llm_, key, data)
            return data
        rounds = max(1, min(4, int(os.getenv('LLM_PAIR_ATTEMPTS', '3'))))
        for rnd in range(rounds):
            if not any(r['status'] in ('pending', 'failed') for r in pair_state.values()) or stopped(llm):
                break
            conflicts.llm_stage(state, g, llm, conf_call, pair_state, add,
                                lambda items, allowed: evidence.verify(items, allowed, lookup), per_call=max(2, per_call // (2 ** rnd)))
        for rec in pair_state.values():
            if rec['status'] == 'pending':
                rec.update(status='skipped', reason='исчерпан бюджет вызовов или время')
        _stage(diag, 'conflicts', llm, t0, c0, k0)

        # ---- Global, second chance: unused budget is spent on the mandatory set-level check before review.
        if any(x['status'] != 'complete' for x in global_groups) and not stopped(llm):
            spare = limit - llm.calls - reserve_critic
            if spare > 0:
                state.log(f'[global] повтор проверки набора после индивидуального этапа (резерв вызовов: {spare})')
                _ceiling(llm, limit - reserve_critic)
                run_global(global_attempts)
        global_ok = all(x['status'] == 'complete' for x in global_groups)
        if not global_ok:
            state.log('[global] полная проверка набора не подтверждена')
        checked_pairs = [r for r in pair_state.values() if r['status'] in ('checked', 'deterministic')]
        pairs_checked = len([r for r in checked_pairs if r['status'] == 'checked'])
        state.log(f"[conflicts] проверено выбранных пар: {len(checked_pairs)}/{len(pair_state)} "
                  f"(из них детерминированно: {len(det_pairs)})")
        _ceiling(llm, limit)
    for rid, s in req_state.items():
        mine = [r for k, r in pair_state.items() if rid in k]
        done = [r for r in mine if r['status'] in ('checked', 'deterministic')]
        s['relations_selected'], s['relations_checked'] = len(mine), len(done)
        s['relations'] = bool(mine) and len(done) == len(mine)

    # De-duplication, stable renumbering, document references.
    # A conflict side that does not state the competing rule is re-bound to the requirement the claim refers to.
    labels = {g.nodes[r]['doc_id']: r for r in g.nodes if g.nodes[r].get('doc_id')}
    for i in state.issues:
        if i.category in CONFLICTS:
            moved = evidence.rebind_conflict_sides(i, lookup, labels, lambda rid: g.neighbors(rid, 8))
            if moved:
                state.log(f'[evidence] {i.id}: сторона противоречия перепривязана ({moved}) — исходная цитата не содержала правила')
    aliases = dedupe.run(state)
    if aliases:
        state.log(f'[dedupe] объединено дублей: {len(aliases)}')
    # Stable, unique IDs: kept findings first, merged duplicates get their own numbers after them (never reused).
    remap = {i.id: f'ISS-{n:03d}' for n, i in enumerate(state.issues, 1)}
    for n, old in enumerate(sorted(aliases, key=lambda x: int(x.split('-')[1])), len(remap) + 1):
        remap[old] = f'ISS-{n:03d}'
    for i in state.issues:
        i.id = remap[i.id]
    final = {}
    for k in aliases:
        v = aliases[k]
        while v in aliases:
            v = aliases[v]
        final[k] = v
    for q in state.questions:
        q.issue_ids = list(dict.fromkeys(remap[final.get(x, x)] for x in q.issue_ids if final.get(x, x) in remap))
    state.duplicates = {remap[k]: remap[v] for k, v in final.items()}
    from .competition import add_reference_checks
    add_reference_checks(state)

    # Reviewer.
    t0, c0, k0 = time.monotonic(), getattr(llm, 'calls', 0), getattr(llm, 'tokens', 0)
    notify(llm, 'critic', critic_total=len(state.issues))
    def critic_call(llm_, state_, label, payload, instr, prefer=None):
        data, key = cached_call(llm_, state_, label, payload, instr, prefer)
        if isinstance(data, list) and {x.get('issue_id') for x in data if isinstance(x, dict)} >= {i['issue_id'] for i in payload['issues']}:
            save(llm_, key, data)
        return data
    reviewed = review.run(state, g, llm, critic_call, notify)
    _stage(diag, 'critic', llm, t0, c0, k0)
    late = dedupe.after_review(state)
    if late:
        state.log('[dedupe] после рецензирования объединено: ' + ', '.join(f'{k} -> {v}' for k, v in late.items()))
        for q in state.questions:
            q.issue_ids = list(dict.fromkeys(late.get(x, x) for x in q.issue_ids))
    active = [i for i in state.issues if not (i.review and i.review['verdict'] in ('rejected', 'duplicate'))]

    # Two-way matrix reconciliation.
    #  findings -> matrix: every active finding marks exactly the properties it affects (one defect may affect several);
    #  matrix -> findings: a model "defect" without a finding on that property is an unlinked hypothesis (✗?);
    #  a property whose only findings were rejected is revised to "unknown". No fallback to unrelated findings.
    finding_criteria = {}
    for i in active:
        for rid in dict.fromkeys(re.findall(r'REQ-\d+', i.location or '')):
            for crit in criteria_of(i):
                finding_criteria.setdefault(rid, {}).setdefault(crit, []).append(i.id)
    for rid, v in per.items():
        mine = [i for i in state.issues if rid in re.findall(r'REQ-\d+', i.location or '')]
        revised, unlinked = [], []
        linked = finding_criteria.get(rid, {})
        for crit, val in list(v['criteria'].items()):
            if crit in linked:
                if val != 'defect':
                    revised.append(f"{crit}: {val} -> defect по {', '.join(linked[crit])}")
                    v['criteria'][crit] = 'defect'
                continue
            if val != 'defect':
                continue
            dead = [i for i in mine if i not in active and crit in criteria_of(i)]
            if dead:
                v['criteria'][crit] = 'unknown'
                revised.append(f"{crit}: замечание {', '.join(i.id for i in dead)} отклонено")
            else:
                unlinked.append(crit)
        v['revised'], v['unlinked'] = revised, unlinked
    state.finding_criteria = finding_criteria

    # Final per-requirement status.
    llm_used = bool(getattr(llm, 'enabled', False) and registry)
    cancelled = bool(getattr(llm, 'cancel', None) and llm.cancel.is_set())
    for rid, s in req_state.items():
        mine = [i for i in state.issues if rid in re.findall(r'REQ-\d+', i.location or '')]
        unreviewed = [i.id for i in mine if not i.review]
        s['review'] = 'n/a' if not mine else ('incomplete' if unreviewed else 'complete')
        if not llm_used:
            s['status'] = 'rules_only'
            continue
        if s['status'] == 'complete' and unreviewed:
            s.update(status='partial', reason='не рецензированы замечания ' + ', '.join(unreviewed))
        if s['status'] in ('pending', 'failed', 'partial') and cancelled:
            s.update(status='cancelled', reason='анализ отменён пользователем')
        elif s['status'] == 'pending':
            s['reason'] = 'не обработано: исчерпан бюджет вызовов или время'
    used = sorted({e['provider'] + ':' + e['model'] for e in getattr(llm, 'events', []) if e['status'] in ('ok', 'salvaged', 'cached')})
    complete = sum(s['status'] == 'complete' for s in req_state.values())
    critic_total = len([i for i in state.issues])
    pairs_open = [k for k, r in pair_state.items() if r['status'] not in ('checked', 'deterministic')]
    partial_run = llm_used and (complete != len(registry) or not global_ok or bool(pairs_open) or reviewed + sum(
        1 for i in state.issues if i.review and i.review.get('model') == 'rules') < critic_total)
    if used:
        state.mode = 'LLM: ' + ', '.join(used) + ('; частичный LLM' if partial_run else '')
    state.llm_events = list(getattr(llm, 'events', []))
    state.log(f'[individual] полностью проверено: {complete}/{len(registry)}; [global] полный проход: {global_ok}; '
              f'[critic] рецензировано: {reviewed}/{critic_total}')
    notify(llm, 'report', checked=complete, total=len(registry), critic_checked=reviewed, critic_total=critic_total)
    state.req_state = req_state
    state.graph = g
    review_models = state.diagnostics.get('review_models', {'available': [], 'participated': []})
    state.diagnostics = {'stages': diag, 'llm': llm.diagnostics() if hasattr(llm, 'diagnostics') else {},
                         'review_models': review_models,
                         'injection_lines': injections, 'conflict_pairs': {'checked': pairs_checked, 'candidates': len(pairs),
                                                                            'deterministic': len(det_pairs)},
                         'pairs': [dict(r, evidence=[{'id': e['id'], 'quote': e['quote']} for e in r['evidence']]) for r in pair_state.values()],
                         'global_groups': global_groups}
    coverage = {'individual_checked': complete, 'individual_total': len(registry), 'global_checked': global_ok,
                'critic_checked': reviewed + sum(1 for i in state.issues if i.review and i.review.get('model') == 'rules'),
                'critic_total': critic_total, 'assessment_saved': len(per),
                'statuses': {k: sum(s['status'] == k for s in req_state.values()) for k in
                             ('pending', 'rules_only', 'partial', 'complete', 'failed', 'cancelled')},
                'incomplete_ids': {rid: {'status': s['status'], 'reason': s['reason']} for rid, s in req_state.items()
                                   if s['status'] not in ('complete', 'rules_only')},
                'conflict_pairs_checked': pairs_checked, 'conflict_pairs_total': len(pairs),
                'pairs_selected': len(pair_state), 'pairs_done': len(pair_state) - len(pairs_open),
                'pairs_open': [f'{a}–{b}' for a, b in pairs_open],
                'global_groups_total': len(global_groups), 'global_groups_done': sum(x['status'] == 'complete' for x in global_groups),
                'relations_complete': sum(1 for s in req_state.values() if s.get('relations')),
                'relations_with_pairs': sum(1 for s in req_state.values() if s.get('relations_selected'))}
    return state, per, coverage
