"""Generic, source-grounded rules for the contest core (v0.12).

Each rule is document-agnostic: it looks for a defect pattern (unfilled values,
HTTP status inconsistencies, parameter type drift, mixed money units), never for
case-specific words. Findings are candidates that the LLM critic re-checks.
Set-level properties (ISO/IEC/IEEE 29148 5.2.6, IEEE 830 4.3) are computed in
`set_properties` and rendered as a table in the report.
"""
from __future__ import annotations

import re
from collections import defaultdict

HTTP_CODES = {200, 201, 202, 204, 301, 302, 304, 400, 401, 403, 404, 405, 409,
              415, 422, 429, 500, 502, 503, 504}
REASON = {200: 'ok', 201: 'created', 202: 'accepted', 204: 'no content', 400: 'bad request',
          401: 'unauthorized', 403: 'forbidden', 404: 'not found', 409: 'conflict',
          422: 'unprocessable', 429: 'too many requests', 500: 'internal server error'}
HTTP_CONTEXT = re.compile(r'результат|статус|возвраща|ответ|http|код|успеш|неуспеш|status|response', re.I)
PLACEHOLDER_TEXT = re.compile(
    r'^(?:[-*•]\s*)?(?:заполня\w+(?:\s+\w+){0,3}|tbd|tbc|todo|уточнить|будет определено|'
    r'определяется позднее|см\. позже|n/?a)\.?$', re.I)
EMPTY_CELL = {'—', '–', '-', 'tbd', 'tbc', '?', '...', '…'}
NOT_APPLICABLE = re.compile(r'^(?:n/?a|н/?п|не\s+применим\w*|не\s+требуется|не\s+используется|нет)\.?$', re.I)
OPTIONAL_SECTION = re.compile(r'необязательн|опционал|optional|при\s+наличии|если\s+применимо', re.I)
ENDPOINT = re.compile(r'^(?:GET|PUT|POST|PATCH|DELETE|HEAD)\s+/|^(?:часть|part)\b', re.I)
UNIT_AFTER = re.compile(r'^\s*(?:₸|kzt|тенге|тиын|руб|usd|eur|%|мс|ms|сек|с\b|мин|шт|запрос|пользоват|байт|кб|мб|символ|знак|дн|час)', re.I)
CONVERSION = re.compile(r'(?:1|один)\s+(?:тенге|₸)\s*=\s*100\s+тиын|100\s+тиын\w*\s*=|'
                        r'(?:сумм|порог|amount)\w*[^.\n]{0,40}(?:[×*]\s*100\b|/\s*100\b|умнож\w*\s+на\s+100|дел\w*\s+на\s+100)|'
                        r'(?:перевод|пересч[её]т|конверт)\w*[^.\n]{0,30}(?:в\s+)?(?:тиын|копе|цент)', re.I)
SERIALIZED = re.compile(r'строк\w*\s+(?:представлен|сериализ)|передаётся\s+строкой|передается\s+строкой|в\s+виде\s+строки|as\s+string', re.I)
EMPTY_ENV = re.compile(r'\b(?:prod|production|test|stage|прод)\s*:\s*[—–-]\s*(?:[.;,]|$)', re.I)
MINOR_UNIT = re.compile(r'тиын\w*|тиын|копе\w+|цент\w*|\bcents?\b', re.I)
MAJOR_UNIT = re.compile(r'тенге|₸|\bkzt\b|руб\w+|доллар\w*|\busd\b', re.I)
PRIORITY = re.compile(r'приоритет|moscow|\bmust\b|\bshould\b|\bcould\b|обязательн\w+\s+для\s+релиза|'
                      r'желательн|высок\w+\s+важн|критичность', re.I)
VERSION_GAP = re.compile(r'(?:верси\w*|дат\w*)[^.\n]{0,60}(?:не\s+заполнен|не\s+указан|отсутств)', re.I)
UNCHECKED = re.compile(r'\|\s*Да\s*/\s*Нет(?:\s*/\s*Не требуется)?\s*\|', re.I)


def _add():
    from .contest_core import add  # late import: contest_core imports this module
    return add


def _cells(text):
    return [c.strip().strip('*').strip('`').strip() for c in text.strip().strip('|').split('|')]


def placeholder_rules(state):
    add = _add()
    titles = {s.id: s.title for s in state.sections}
    for r in state.requirements:
        text = r.text.strip()
        if OPTIONAL_SECTION.search(titles.get(r.section_id, '')):
            continue   # optional template section: emptiness is allowed
        if PLACEHOLDER_TEXT.match(text):
            add(state, 'incomplete', [r.id], 'Раздел не заполнен',
                f'В разделе «{titles.get(r.section_id, "").split(" / ")[-1]}» вместо требований стоит заглушка. '
                'Содержание раздела не определено, проверить и протестировать его нельзя.',
                'major', 'Кто и когда заполнит раздел и какие требования в нём должны быть?')
            continue
        if text.startswith('|'):
            cells = _cells(text)
            # Only key/value rows: in wide tables a dash usually means "not applicable".
            if len(cells) == 2:
                values = cells[1:]
                if NOT_APPLICABLE.match(values[0]):
                    continue
                if any(v.casefold() in EMPTY_CELL for v in values) or any(EMPTY_ENV.search(v) for v in values):
                    add(state, 'incomplete', [r.id], f'Не заполнено значение «{cells[0]}»',
                        'Поле присутствует в шаблоне, но значение отсутствует (прочерк). '
                        'Без него реализация и тестирование неполные.',
                        'minor', f'Какое значение должно быть у поля «{cells[0]}»?')


def scope_of(title):
    """Endpoint scope of a section path: up to the endpoint/part heading, so statuses of different APIs never mix."""
    parts = title.split(' / ')
    for i, p in enumerate(parts):
        if ENDPOINT.search(p.strip()):
            last = i
    try:
        return ' / '.join(parts[:last + 1])
    except NameError:
        return ' / '.join(parts[:2])


def http_codes(text):
    out = []
    for m in re.finditer(r'(?<!\d\s)(?<![\d.,])\b([1-5]\d\d)\b(?![.,]?\d)(?!\s\d{3})', text):
        if int(m.group(1)) in HTTP_CODES and not UNIT_AFTER.match(text[m.end():m.end() + 12]):
            out.append(int(m.group(1)))
    return out


def http_status_rules(state):
    add = _add()
    titles = {s.id: s.title for s in state.sections}
    by_scope = defaultdict(lambda: {'declared': {}, 'mentioned': defaultdict(list), 'reqs': []})
    section_code = {}
    for s in state.sections:
        m = re.search(r'(?:^| / )([1-5]\d\d)\.', s.title)
        if m and int(m.group(1)) in HTTP_CODES:
            section_code[s.id] = int(m.group(1))
    for r in state.requirements:
        sc = by_scope[scope_of(titles.get(r.section_id, ''))]
        sc['reqs'].append(r)
        m = re.match(r'^\s*\*{0,2}([1-5]\d\d)\.?\*{0,2}\.?\s', r.text)
        if m and int(m.group(1)) in HTTP_CODES:
            sc['declared'].setdefault(int(m.group(1)), r.id)
        for c in re.findall(r'(?:^|;\s*|:\s*)([1-5]\d\d)\s*[—–-]\s*\w', r.text):
            if int(c) in HTTP_CODES:
                sc['declared'].setdefault(int(c), r.id)   # inline "200 — сохранено; 400 — ..." lists
        if HTTP_CONTEXT.search(r.text):
            for c in http_codes(r.text):
                sc['mentioned'][c].append(r.id)
    for scope, sc in by_scope.items():
        declared, mentioned = sc['declared'], sc['mentioned']
        if not declared:
            continue
        for r in sc['reqs']:
            own = section_code.get(r.section_id)
            for c in re.findall(r'возвраща\w*\s+(?:код\s+|статус\s+)?([1-5]\d\d)', r.text, re.I):
                c = int(c)
                if own and c != own and c in HTTP_CODES:
                    ids = [declared[own], r.id] if own in declared and declared[own] != r.id else [r.id]
                    add(state, 'contradiction' if len(ids) > 1 else 'ambiguity', ids,
                        f'Статус {own} описан, но фактически возвращается {c}',
                        f'Раздел статуса {own} содержит правило, по которому возвращается {c}. '
                        f'Неясно, используется ли {own} вообще и описан ли {c} в списке статусов.',
                        'major', f'В каком случае возвращается {own}, а в каком {c}? Нужно ли описать {c} в списке статусов?')
        for code, rids in sorted(mentioned.items()):
            if code not in declared:
                rids = list(dict.fromkeys(rids))[:3]
                add(state, 'incomplete', rids, f'Статус {code} упомянут, но не описан',
                    f'Код {code} встречается в тексте этого API, но в его списке статусов нет описания, условий и примера ответа.',
                    'major', f'Когда возвращается {code} и какое тело ответа при этом?')
        for sid, code in section_code.items():
            if scope_of(titles.get(sid, '')) != scope:
                continue
            title = titles.get(sid, '').split(' / ')[-1].casefold()
            other = [c for c, phrase in REASON.items() if c != code and re.search(r'\b' + phrase + r'\b', title)
                     and not re.search(r'\b' + REASON.get(code, '#') + r'\b', title)]
            reqs = [r for r in sc['reqs'] if r.section_id == sid]
            if other and reqs and code in declared:
                add(state, 'ambiguity', [declared[code], reqs[0].id],
                    f'Заголовок статуса {code} содержит фразу другого кода ({other[0]})',
                    f'Заголовок раздела «{titles[sid].split(" / ")[-1]}» сочетает код {code} и смысл кода {other[0]}. '
                    'Неясно, какой код ожидать клиенту.', 'minor',
                    f'Какой код возвращается в этом случае: {code} или {other[0]}?')


def parameter_type_rules(state):
    """Same parameter, same endpoint scope, different formats -> candidate unless serialization is described."""
    add = _add()
    titles = {s.id: s.title for s in state.sections}
    seen = defaultdict(list)
    for r in state.requirements:
        if not r.text.startswith('|'):
            continue
        cells = _cells(r.text)
        if len(cells) >= 2 and re.fullmatch(r'[A-Za-z_][\w.]*', cells[0]) and re.fullmatch(
                r'(?:string|integer|int|long|number|boolean|bool|decimal|date|datetime|array|object)(?:\s*\(.*\))?',
                cells[1], re.I):
            seen[(scope_of(titles.get(r.section_id, '')), cells[0])].append((cells[1].split()[0].lower(), r.id, r.text))
    for (scope, name), items in seen.items():
        types = {t for t, _, _ in items}
        if len(types) > 1:
            if any(SERIALIZED.search(t) for _, _, t in items) or SERIALIZED.search(state.raw_text):
                continue
            ids = list(dict.fromkeys(rid for _, rid, _ in items))
            add(state, 'contradiction', ids, f'Параметр «{name}» имеет разные типы',
                'В одном API параметр описан с разными форматами (' + ', '.join(sorted(types)) +
                ') и правило преобразования не указано. Клиент и сервер могут по-разному сериализовать и проверять значение.',
                'minor', f'Какой тип у «{name}» в запросе и в ответе и как выполняется преобразование?')


def money_unit_rules(state):
    add = _add()
    for r in state.requirements:
        if MINOR_UNIT.search(r.text) and MAJOR_UNIT.search(r.text) and not CONVERSION.search(state.raw_text):
            add(state, 'ambiguity', [r.id], 'Денежные величины в разных единицах',
                'В одном требовании суммы заданы в разных единицах (дробная и основная валюта). '
                'Не определено правило пересчёта и округления при сравнении.',
                'major', 'В каких единицах хранятся и сравниваются суммы и как округляются значения при пересчёте?')


def run(state):
    for rule in (placeholder_rules, http_status_rules, parameter_type_rules, money_unit_rules):
        try:
            rule(state)
        except (ValueError, KeyError, IndexError, re.error) as exc:  # a rule must never break the run
            state.log(f'[rules] {rule.__name__} пропущено: {type(exc).__name__}')
