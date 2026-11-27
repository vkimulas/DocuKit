"""Contradiction search (v0.13): deterministic detectors + a focused LLM stage on related pairs.

Detectors are generic patterns, not document answers:
  * absolute limit vs. override/exception without a declared priority;
  * incompatible numeric ranges of the same quantity and unit;
  * a business rule that binds a period to one event vs. an acceptance criterion
    whose expected result follows another event's date.
The LLM stage checks candidate pairs from the relation graph against a taxonomy of
conflict types and must return a quote for each side; quotes are verified in code.
"""
from __future__ import annotations

import re

from . import graph as G

MONTHS = ['январ', 'феврал', 'март', 'апрел', 'ма', 'июн', 'июл', 'август', 'сентябр', 'октябр', 'ноябр', 'декабр']
MONTH_RX = r'(январ\w*|феврал\w*|март\w*|апрел\w*|ма[яйе]\w*|июн\w*|июл\w*|август\w*|сентябр\w*|октябр\w*|ноябр\w*|декабр\w*)'
DATE = re.compile(r'(\d{1,2})\s+' + MONTH_RX, re.I)
MONTH_WORD = re.compile(r'(?<!\d\s)\b' + MONTH_RX + r'|\b(январск|февральск|мартовск|апрельск|майск|июньск|июльск|августовск|'
                        r'сентябрьск|октябрьск|ноябрьск|декабрьск)\w*', re.I)
# Event roots: what a date can refer to. Nouns and verbs are mapped to the same root.
EVENTS = {
    'соверш': r'соверш\w*|покупк\w*|операци\w*|платеж\w*|платёж\w*',
    'получ': r'получ\w*|поступ\w*|доставл\w*|пришл\w*|приход\w*',
    'провед': r'провед\w*|провест\w*|провод\w*|клиринг\w*|списан\w*|обработ\w*',
    'созда': r'созда\w*|регистрац\w*',
}
RULE_EVENT = re.compile(r'по\s+дат\w*\s+(\w+)', re.I)
DECLARED = re.compile(r'за\s+исключением|кроме\s+случа|исключени\w*\s+(?:из|для|составля)|имеет\s+приоритет|'
                      r'приоритет\w*\s+(?:над|у)|не\s+распространя|переопределя|в\s+отличие\s+от|если\s+иное\s+не|'
                      r'по\s+умолчанию|как\s+правило|допуска\w*\s+исключени', re.I)
RANGE = re.compile(r'(?:от\s+)?(\d{1,3}(?:[  ]\d{3})+|\d+)\s*(?:–|—|-|до)\s*(\d{1,3}(?:[  ]\d{3})+|\d+)\s*'
                   r'(kzt|тенге|₸|руб\w*|usd|eur|%|мс|ms|секунд\w*|сек|минут\w*|дн\w*|шт\w*)?', re.I)
UNIT = {'kzt': 'KZT', 'тенге': 'KZT', '₸': 'KZT', 'мс': 'ms', 'ms': 'ms', '%': '%'}

TAXONOMY = [
    'абсолютное ограничение против исключения без заданного приоритета',
    'запрет против обязательного действия',
    'несовместимые числовые диапазоны одной величины',
    'несовместимые состояния системы',
    'функциональное требование против API-контракта',
    'бизнес-правило против критерия приёмки',
    'конфликт временных условий (дата, период, часовой пояс)',
    'конфликт повторной обработки событий (идемпотентность)',
    'разные результаты при одинаковых предусловиях',
]


def _num(s):
    return int(s.replace(' ', '').replace(' ', ''))


def _unit(u):
    u = (u or '').casefold()
    for k, v in UNIT.items():
        if u.startswith(k):
            return v
    return u[:3]


def _sentences(text):
    return [s for s in re.split(r'(?<=[.!?;])\s+', text) if s.strip()]


NON_EVENT = re.compile(r'^(?:в|на|по|до|от|и|а|с|за|к|о|об|при|был\w*|будет|время|времени|час\w*|минут\w*|систем\w*|'
                       r'клиент\w*|сумм\w*|счет\w*|счёт\w*|дат\w*|числ\w*|год\w*)$', re.I)


def _event_of(word):
    """Event key of a word: a known synonym group, otherwise a 5-letter stem of a content word."""
    w = word.casefold().replace('ё', 'е')
    for root, rx in EVENTS.items():
        if re.fullmatch(rx, w):
            return root
    if len(w) >= 5 and not NON_EVENT.match(w):
        return w[:5]
    return None


# Scope facets: two numeric limits or two rules with different operation/subject/channel/period are different rules.
SCOPE_FACETS = {
    'operation': {'in': r'пополн\w*|зачисл\w*|внесени\w*|deposit|top-?up', 'out': r'вывод\w*|сняти\w*|сним\w*|выдач\w*\s+наличн|withdraw',
                  'transfer': r'перевод\w*|transfer', 'pay': r'оплат\w*|покупк\w*|платеж\w*|платёж\w*|payment', 'refund': r'возврат\w*|refund'},
    'subject': {'person': r'физическ\w*\s+лиц|\bфл\b|частн\w*\s+клиент', 'legal': r'юридическ\w*\s+лиц|\bюл\b|организаци\w*|компани\w*',
                'entrepreneur': r'\bип\b|предпринимател\w*', 'resident': r'(?<!не)резидент\w*', 'nonresident': r'нерезидент\w*'},
    'channel': {'online': r'онлайн|интернет-?банк\w*|мобильн\w*\s+приложен\w*', 'atm': r'банкомат\w*|\batm\b', 'branch': r'касс\w*|отделени\w*|офис\w*'},
    'period': {'day': r'сутк\w*|сутки|в\s+день|ежедневн\w*', 'week': r'недел\w*', 'month': r'месяц\w*|ежемесячн\w*', 'year': r'\bгод\w*|ежегодн\w*'},
    'currency': {'kzt': r'тенге|₸|\bkzt\b', 'usd': r'доллар\w*|\busd\b', 'eur': r'евро|\beur\b', 'rub': r'рубл\w*|\brub\b'},
}
QUANT = re.compile(r'^(?:один|одного|одной|одно|одну|такой|такого|такое|такую|раз|двух|два|трёх|трех|три|более|чем|\d+)$', re.I)
QUALIFIER_PREP = ('о', 'об', 'по', 'для', 'при')


def facets(text):
    out = {}
    for facet, values in SCOPE_FACETS.items():
        hit = {label for label, rx in values.items() if re.search(rx, text, re.I)}
        if hit:
            out[facet] = hit
    return out


def different_scope(a, b):
    """True when both texts name the same facet (operation, subject, channel, period, currency) with disjoint values."""
    fa, fb = facets(a), facets(b)
    return [f for f in fa.keys() & fb.keys() if not fa[f] & fb[f]]


def limited_object(sentence):
    """Stem of the noun right after an absolute quantifier: «не более одного уведомления» -> «уведомлени»."""
    m = G.LIMIT.search(sentence)
    if not m:
        return None
    end = m.end() + len(re.match(r'[A-Za-zА-Яа-яЁё]*', sentence[m.end():]).group(0))   # skip the rest of «допуска|ется»
    for w in re.findall(r'[A-Za-zА-Яа-яЁё]+|\d+', sentence[end:])[:6]:
        if QUANT.match(w) or len(w) < 3:
            continue
        return G.stem(w)
    # «можно продлить не более двух раз»: the limited action stands before the quantifier.
    for w in reversed(re.findall(r'[A-Za-zА-Яа-яЁё]+', sentence[:m.start()])[-3:]):
        if len(w) >= 4 and w.casefold() not in G.STOP and not QUANT.match(w):
            return G.stem(w)
    return None


def qualifier(sentence, obj):
    """Content stems of «<object> о/об/по/для <X Y>» for the given object stem, or None."""
    words = re.findall(r'[A-Za-zА-Яа-яЁё]+', sentence)
    for i, w in enumerate(words):
        if G.stem(w) == obj and i + 1 < len(words) and words[i + 1].casefold() in QUALIFIER_PREP:
            tail = [G.stem(x) for x in words[i + 2:i + 5] if len(x) >= 4][:2]
            return set(tail) or None
    return None


def limit_vs_override(state, g, add):
    found = []
    for e in g.edges:
        if e.type != 'exception_to':
            continue
        over, lim = g.nodes[e.src], g.nodes[e.dst]
        if DECLARED.search(over['text']) or DECLARED.search(lim['text']):
            continue   # the document states which rule wins: an exception, not a contradiction
        lim_s = next((s for s in _sentences(lim['text']) if G.LIMIT.search(s)), '')
        over_s = next((s for s in _sentences(over['text']) if G.OVERRIDE.search(s)), '')
        obj = limited_object(lim_s)
        over_terms = G.terms(over_s)
        if not obj or obj not in over_terms:
            continue   # the override does not act on the limited object
        q1, q2 = qualifier(lim_s, obj), qualifier(over_s, obj)
        if q1 and q2 and not q1 & q2:
            continue   # different kinds of the same object (e.g. different notification categories)
        if different_scope(lim_s, over_s):
            continue   # different operation / subject / channel / period
        ids = [e.dst, e.src]
        label = lambda rid: g.nodes[rid]['doc_id'] or rid
        issue = add(state, 'unresolved_rule_precedence', ids, f'Ограничение {label(e.dst)} и исключение {label(e.src)} без заданного приоритета',
            f'{label(e.dst)} задаёт абсолютное ограничение, а {label(e.src)} требует действия «даже если/независимо от» '
            'для того же объекта. Документ не определяет, является ли второе правило допустимым исключением из первого и какое '
            'имеет приоритет; при буквальном чтении одно из требований будет нарушено. Нужно решение заказчика.',
            'major', f'Какое правило имеет приоритет: ограничение {label(e.dst)} или исключение {label(e.src)}? '
                     'Нужно ли явно указать исключение в формулировке ограничения?', agent='conflict-rules')
        if issue is not None:
            word = next((w for w in re.findall(r'[A-Za-zА-Яа-яЁё]+', lim_s) if G.stem(w) == obj), obj)
            issue.proof = {'type': 'precedence', 'object': obj, 'object_word': word.casefold(), 'incompatible': False,
                           'sides': [{'id': e.dst, 'label': label(e.dst), 'rule': lim_s.strip()},
                                     {'id': e.src, 'label': label(e.src), 'rule': over_s.strip()}]}
        g.add(e.src, e.dst, 'contradicts', 'ограничение против исключения без приоритета')
        found.append(tuple(sorted(ids)))
    return found


def numeric_ranges(state, g, add):
    ranges = {}
    for rid, n in g.nodes.items():
        out = []
        for m in RANGE.finditer(n['text']):
            lo, hi = _num(m.group(1)), _num(m.group(2))
            unit = _unit(m.group(3))
            if lo < hi and unit:
                ctx = n['text'][max(0, m.start() - 80):m.start()]
                sentence = next((x for x in _sentences(n['text']) if m.group(0).strip() in x), n['text'])
                out.append((lo, hi, unit, G.terms(ctx), m.group(0).strip(), sentence))
        if out:
            ranges[rid] = out
    found = []
    ids = sorted(ranges)
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            linked = g.score(a, b) > 0.05 or any({e.src, e.dst} == {a, b} for e in g.edges)
            if not linked:
                continue
            for lo1, hi1, u1, t1, s1, sent1 in ranges[a]:
                for lo2, hi2, u2, t2, s2, sent2 in ranges[b]:
                    if u1 != u2 or (lo1, hi1) == (lo2, hi2):
                        continue
                    if different_scope(sent1 + ' ' + g.nodes[a]['section'], sent2 + ' ' + g.nodes[b]['section']):
                        continue   # e.g. deposit vs withdrawal limits, individuals vs legal entities
                    same_quantity = bool(t1 & t2) or (lo1 == lo2) != (hi1 == hi2)
                    if not same_quantity:
                        continue
                    la, lb = g.nodes[a]['doc_id'] or a, g.nodes[b]['doc_id'] or b
                    issue = add(state, 'contradiction', [a, b], f'Разные допустимые диапазоны: {la} и {lb}',
                        f'Для одной величины указаны разные границы: «{s1}» и «{s2}». Реализация и проверка '
                        'одной из сторон приведут к нарушению другой.', 'major',
                        f'Какой диапазон верный ({s1} или {s2}) и где он должен быть зафиксирован?', agent='conflict-rules')
                    if issue is not None:
                        issue.proof = {'type': 'numeric', 'unit': u1, 'incompatible': True,
                                       'parameter': sorted(t1 & t2)[:4],
                                       'sides': [{'id': a, 'label': la, 'rule': s1, 'range': [lo1, hi1]},
                                                 {'id': b, 'label': lb, 'rule': s2, 'range': [lo2, hi2]}]}
                    g.add(a, b, 'contradicts', 'несовместимые числовые диапазоны')
                    found.append((a, b))
    return found


MONTHS_FULL = ['январь', 'февраль', 'март', 'апрель', 'май', 'июнь', 'июль', 'август', 'сентябрь', 'октябрь', 'ноябрь', 'декабрь']


def _month_index(word):
    w = word.casefold()
    for i, m in enumerate(MONTHS):
        if w.startswith(m) and (m != 'ма' or re.match(r'ма[яйе]', w)):
            return i
    return None


def temporal_rule_vs_acceptance(state, g, add):
    rules = []
    for rid, n in g.nodes.items():
        for m in RULE_EVENT.finditer(n['text']):
            ev = _event_of(m.group(1))
            if ev and re.search(r'месяц|период|сутк|день|недел|расход|учит|счетчик|счётчик', n['text'], re.I):
                rules.append((rid, ev, m.group(0)))
    found = []
    for rid, n in g.nodes.items():
        if n['kind'] != 'acceptance' and not n['text'].lstrip().startswith('|'):
            continue
        text = n['text']
        dates = list(DATE.finditer(text))
        if len(dates) < 2:
            continue
        events = {}
        for d in dates:
            before = text[max(0, d.start() - 40):d.start()]
            words = re.findall(r'[А-Яа-яЁё]+', before)
            ev = next((_event_of(w) for w in reversed(words) if _event_of(w)), None)
            mi = _month_index(d.group(2))
            if ev and mi is not None and ev not in events:
                events[ev] = (mi, d.group(0))
        if len(events) < 2 or len({m for m, _ in events.values()}) < 2:
            continue
        last = dates[-1].end()
        outcome = [_month_index(m.group(1) or m.group(2)) for m in MONTH_WORD.finditer(text[last:])]
        outcome = [o for o in outcome if o is not None]
        if not outcome:
            continue
        expected = outcome[0]
        for rule_id, ev, phrase in rules:
            if rule_id == rid or ev not in events:
                continue
            linked = g.score(rid, rule_id) > 0.05 or any({e.src, e.dst} == {rid, rule_id} for e in g.edges)
            rule_month, rule_date = events[ev]
            other = [(k, v) for k, v in events.items() if k != ev and v[0] == expected]
            if linked and rule_month != expected and other:
                lr, la = g.nodes[rule_id]['doc_id'] or rule_id, n['doc_id'] or rid
                issue = add(state, 'contradiction', [rule_id, rid], f'Правило периода {lr} противоречит критерию приёмки {la}',
                    f'{lr} относит сумму к месяцу «{phrase}», то есть к {rule_date}. Критерий {la} ожидает учёт в месяце '
                    f'другого события ({other[0][1][1]}). Тест по критерию приёмки опровергнет правило или наоборот.',
                    'major', f'По какой дате относится операция к месяцу: «{phrase}» или по дате другого события? '
                             f'Исправить {lr} или {la}?', agent='conflict-rules')
                if issue is not None:
                    issue.proof = {'type': 'temporal', 'incompatible': True, 'event': ev,
                                   'sides': [{'id': rule_id, 'label': lr, 'rule': phrase, 'month': MONTHS_FULL[rule_month]},
                                             {'id': rid, 'label': la, 'rule': other[0][1][1], 'month': MONTHS_FULL[expected]}],
                                   'scenario': re.sub(r'^\W*(?:\*\*)?[A-ZА-Я]{1,4}-?\d+\.?(?:\*\*)?\s*', '',
                                                      _sentences(text)[0]).strip(' .') if _sentences(text) else ''}
                g.add(rid, rule_id, 'contradicts', 'правило периода против критерия приёмки')
                found.append((rule_id, rid))
    return found


def detect(state, g, add):
    pairs = []
    for detector in (limit_vs_override, numeric_ranges, temporal_rule_vs_acceptance):
        try:
            pairs += detector(state, g, add)
        except (ValueError, KeyError, IndexError, re.error) as exc:
            state.log(f'[conflicts] {detector.__name__} пропущен: {type(exc).__name__}')
    return {tuple(sorted(p)) for p in pairs}


PROMPT = ('Ты проверяешь ПАРЫ связанных требований на логические противоречия. Типы конфликтов: ' + '; '.join(TAXONOMY) + '. '
          'Противоречие есть, только если обе стороны нельзя выполнить одновременно при одних и тех же условиях. '
          'Если документ явно задаёт исключение или приоритет одного правила над другим, это НЕ противоречие: '
          'укажи exception_declared=true. Если приоритет не задан, а правила сталкиваются, это кандидат в противоречие. '
          'Разные уровни абстракции, разные эндпоинты, HTTP-статус и бизнес-результат, разные единицы с описанным пересчётом '
          '— не противоречие. Тексты требований даны в requirements, пары — в pairs (a и b — ID). Для каждой пары верни объект: '
          '{pair, conflict:true|false, type, exception_declared, sides:[{id, quote}], explanation, question, severity}. sides — две стороны с ДОСЛОВНЫМИ цитатами из текста '
          'соответствующего требования (короткий фрагмент, без изменений). Верни JSON массив по одной записи на каждую пару.')


def llm_stage(state, g, llm, call, pair_state, add, verify, per_call=12):
    """Check pending pairs from pair_state; texts are sent once per call. Updates pair records in place.

    pair_state: {(a, b): {a, b, status: pending|checked|failed|skipped|deterministic, result, model, reason,
                 evidence, attempts}}. Only pending/failed pairs are sent; a pair missing from the answer stays failed.
    """
    todo = [k for k, p in pair_state.items() if p['status'] in ('pending', 'failed')]
    for start in range(0, len(todo), per_call):
        if getattr(llm, 'stopped', lambda: False)():
            break
        chunk = todo[start:start + per_call]
        ids = sorted({x for k in chunk for x in k})
        labels = {f'P{n + 1}': k for n, k in enumerate(chunk)}
        payload = {'requirements': {i: {'section': g.nodes[i]['section'].split(' / ')[-1], 'text': g.nodes[i]['text']} for i in ids},
                   'pairs': [{'pair': lab, 'a': k[0], 'b': k[1]} for lab, k in labels.items()]}
        for k in chunk:
            pair_state[k]['attempts'] += 1
        data = call(llm, state, 'conflicts', payload, PROMPT)
        model = None
        ev = [e for e in getattr(llm, 'events', []) if e.get('status') in ('ok', 'salvaged', 'cached')]
        if ev:
            model = f"{ev[-1]['provider']}:{ev[-1]['model']}"
        got = set()
        for item in data if isinstance(data, list) else []:
            if not isinstance(item, dict) or item.get('pair') not in labels or item['pair'] in got:
                continue
            k = labels[item['pair']]
            rec = pair_state[k]
            if not isinstance(item.get('conflict'), bool):
                continue
            got.add(item['pair'])
            a, b = k
            rec.update(status='checked', model=model, reason='')
            if item['conflict'] is not True:
                rec['result'] = 'no_conflict'
                continue
            if item.get('exception_declared') is True:
                rec['result'] = 'exception_declared'
                state.log(f'[conflicts] {a}/{b}: исключение задано в документе — не противоречие')
                continue
            sides = item.get('sides') if isinstance(item.get('sides'), list) else []
            ok, problems = verify(sides, {a, b})
            rec['evidence'] = ok
            if len({x['id'] for x in ok}) < 2:
                rec['result'] = 'conflict_without_quotes'
                state.log(f'[conflicts] {a}/{b}: кандидат отклонён — нет проверяемой цитаты для каждой стороны')
                continue
            rec['result'] = 'conflict'
            sev = item.get('severity') if item.get('severity') in ('critical', 'major', 'minor') else 'major'
            cat = 'unresolved_rule_precedence' if re.search(r'приоритет|исключени', str(item.get('type') or ''), re.I) else 'contradiction'
            issue = add(state, cat, [a, b], str(item.get('type') or 'Противоречие')[:160],
                        str(item.get('explanation') or '')[:1500], sev, str(item.get('question') or '')[:500],
                        agent='conflicts+llm', evidence_items=ok, model=model)
            if issue:
                g.add(a, b, 'contradicts', 'подтверждено цитатами обеих сторон (LLM)')
        for lab, k in labels.items():
            if lab not in got and pair_state[k]['status'] != 'checked':
                pair_state[k].update(status='failed', reason='нет корректного ответа по паре' if data is not None else 'ошибка вызова модели')
    return pair_state
