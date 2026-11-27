"""Evidence checks (v0.13): model quotes are verified against the source, never trusted.

* `verify` accepts a quote only if it is a verbatim fragment (whitespace/markdown-insensitive)
  of the requirement the model attributed it to; a quote found in another requirement is
  reported as a swapped ID.
* `absence_search` looks for supposedly missing information elsewhere in the document
  before an "information is missing" claim can be accepted.
"""
from __future__ import annotations

import re

from . import graph as G

MIN_QUOTE = 6


def normalize(text: str) -> str:
    t = str(text or '').casefold().replace('ё', 'е')
    t = re.sub(r'[*_`|#>]+', ' ', t)
    t = re.sub(r'[«»„“”"\']', '"', t)
    t = re.sub(r'[–—−]', '-', t)
    t = t.replace(' ', ' ')
    t = re.sub(r'\s+', ' ', t)
    return t.strip(' .;:,')


def verify(items, allowed, lookup):
    """items: [{id, quote, explains?}] -> (valid items, problems)."""
    ok, problems = [], []
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict):
            problems.append('элемент доказательства не объект')
            continue
        rid, quote = it.get('id'), it.get('quote')
        if not isinstance(rid, str) or rid not in allowed or rid not in lookup:
            problems.append(f'ID {rid!r} вне проверяемого набора')
            continue
        q = normalize(quote)
        if len(q) < MIN_QUOTE:
            problems.append(f'{rid}: пустая или слишком короткая цитата')
            continue
        if q in normalize(lookup[rid]):
            ok.append({'id': rid, 'quote': str(quote).strip(), 'explains': str(it.get('explains') or '')[:400],
                       'source': 'model'})
            continue
        other = [x for x, t in lookup.items() if x != rid and q in normalize(t)]
        problems.append(f'{rid}: цитата принадлежит {other[0]} (перепутан ID)' if other else f'{rid}: цитата не найдена в тексте')
    return ok, problems


def absence_search(g, absence, ids):
    """Return requirement IDs that may already contain the 'missing' information."""
    if not isinstance(absence, dict):
        return []
    words = []
    for t in absence.get('search_terms') or []:
        if isinstance(t, str):
            words += re.findall(r'[A-Za-zА-Яа-яЁё0-9_\-]{3,}', t)
    if not words and isinstance(absence.get('missing'), str):
        words = [w for w in re.findall(r'[A-Za-zА-Яа-яЁё]{4,}', absence['missing'])][:6]
    terms = {G.stem(w) for w in words} - G.STOP
    return g.search(terms, exclude=set(ids))[:5] if terms else []


# ---- v0.15: each side of a conflict must state a concrete competing rule -------------------------------------------
NUM = re.compile(r'(?<![\w-])(?:\d{1,3}(?:[ \u00a0]\d{3})+|\d+)(?:[.,]\d+)?')
RULE_WORD = re.compile(r'\d|должн|обязан|не\s+более|не\s+менее|не\s+чаще|не\s+реже|допуска|запрещ|только|нельзя|не\s+может|'
                       r'требует|учитыва|отправля|по\s+дате|включительно|диапазон|ожида|равн|не\s+позднее|не\s+раньше|'
                       r'независимо|даже\s+если|в\s+любом\s+случае|возвраща|отклоня|принима|блокир', re.I)


def numbers(text):
    """Normalised numbers (amounts, limits, durations), e.g. '5 000' -> '5000'. Digits of IDs (F-01, REQ-016) are skipped."""
    out = []
    for m in NUM.finditer(str(text or '')):
        out.append(re.sub(r'[\s ]', '', m.group(0)).replace(',', '.').rstrip('.'))
    return list(dict.fromkeys(out))


def side_problems(issue, texts):
    """'' if every quoted side of a conflict states a rule; otherwise the reason. Rule evidence (whole text) passes."""
    items = [e for e in issue.evidence_items if e.get('source', 'model') == 'model']
    if not items:
        return ''
    claim = issue.title + ' ' + issue.description
    claimed_nums = numbers(claim)
    numeric = len(claimed_nums) >= 2 or (issue.proof or {}).get('type') == 'numeric'
    by_side = {}
    for e in items:
        by_side.setdefault(e['id'], []).append(e['quote'])
    for rid, quotes in by_side.items():
        joined = ' '.join(quotes)
        if numeric and not (set(numbers(joined)) & set(claimed_nums) if claimed_nums else numbers(joined)):
            return f'цитата {rid} не содержит конкурирующего числового ограничения из заявленного противоречия'
        if not RULE_WORD.search(joined):
            return f'цитата {rid} не формулирует правило, участвующее в противоречии'
    return ''


def _sentence_with(text, needle):
    for s in re.split(r'(?<=[.;!?])\s+|\n', text):
        if needle in numbers(s):
            return re.sub(r'^\W*(?:\*\*)?[A-ZА-Я]{1,4}-?\d+\.?(?:\*\*)?\s*', '', s).strip(' |')
    return ''


def rebind_conflict_sides(issue, lookup, labels, neighbours):
    """Replace a quoted side that does not prove the conflict with the requirement the claim actually refers to.

    The claimed competing number (or a label such as «F-01» named in the explanation) is searched in the related
    requirements; the binding is changed only if exactly one candidate contains it verbatim. Returns a note or ''.
    """
    if not issue.evidence_items:
        return ''
    texts = {r: lookup[r] for r in RID.findall(issue.location or '') if r in lookup}
    bad = side_problems(issue, texts)
    if not bad:
        return ''
    weak = re.search(r'REQ-\d+', bad)
    weak = weak.group(0) if weak else None
    keep = [e for e in issue.evidence_items if e['id'] != weak]
    kept_ids = {e['id'] for e in keep}
    claim = issue.title + ' ' + issue.description
    have = set(numbers(' '.join(e['quote'] for e in keep)))
    wanted = [n for n in numbers(claim) if n not in have]
    pool = set()
    for rid in kept_ids:
        pool |= set(neighbours(rid))
    for lab, rid in labels.items():
        if lab and re.search(r'(?<![\w-])' + re.escape(lab) + r'(?![\w-])', claim):
            pool.add(rid)
    pool -= kept_ids
    found = []
    for rid in sorted(pool):
        present = set(numbers(lookup.get(rid, '')))
        hit = next((n for n in wanted if n in present), None) if wanted else None
        if hit:
            found.append((rid, hit))
    if len({r for r, _ in found}) != 1:
        return ''
    rid, num = found[0]
    quote = _sentence_with(lookup[rid], num) or lookup[rid]
    if normalize(quote) not in normalize(lookup[rid]):
        return ''
    issue.evidence_items = keep + [{'id': rid, 'quote': quote, 'explains': 'привязка исправлена: сторона содержит заявленное ограничение',
                                    'source': 'model'}]
    ids = list(dict.fromkeys(list(kept_ids) + [rid]))
    issue.location = ', '.join(sorted(ids, key=lambda x: int(x.split('-')[1])))
    issue.evidence_quotes = [e['quote'] for e in issue.evidence_items]
    note = f'rebound:{weak}->{rid}'
    issue.provenance.append(note)
    return f'{weak} -> {rid}'


RID = re.compile(r'REQ-\d+')
