"""Semantic de-duplication of findings (v0.15).

A finding gets a *defect signature*: the defect marker (vague word, open list, numeric
conflict, placeholder, ...), its requirements and quoted spans. Two findings are merged
when they describe the same defect of the same requirement(s); a broad finding that
re-describes defects already reported by narrower findings is trimmed to the remaining
requirements (or marked as a duplicate). Different defects of one requirement are kept.
Severity is never raised because several agents reported the same thing.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

from .evidence import normalize

RID = re.compile(r'REQ-\d+')
MARKERS = [
    ('vague-speed', r'быстр|оперативн|своевремен|немедленн\w*\s+без|в\s+кратчайш'),
    ('vague-quality', r'удобн|интуитивн|современн|надежн|надёжн|эффективн|качествен|гибк|оптимальн|user-friendly'),
    ('open-list', r'и\s*т\.?\s*д|и\s*т\.?\s*п|и\s+др\.|и\s+прочее|открыт\w*\s+(?:перечень|перечислен|список)'),
    ('placeholder', r'заглушк|не\s+заполнен|tbd|уточнить\s+позже|заполняются'),
    ('optional', r'при\s+необходимости|по\s+возможности|желательно|может\s+быть'),
]
ORDER = {'critical': 0, 'major': 1, 'minor': 2}
CONFLICTS = ('contradiction', 'interface_semantics', 'unresolved_rule_precedence')


def ids_of(issue):
    return list(dict.fromkeys(RID.findall(issue.location or '')))


def markers(issue):
    text = (issue.title + ' ' + issue.description).casefold()
    out = {name for name, rx in MARKERS if re.search(rx, text)}
    if issue.category in CONFLICTS:
        out.add('conflict:' + ','.join(sorted(ids_of(issue))))
    nums = tuple(sorted(set(re.findall(r'\d[\d ]{2,}', issue.description))))
    if nums and issue.category in CONFLICTS + ('ambiguity', 'incomplete'):
        out.add('nums:' + '|'.join(n.replace(' ', '') for n in nums))
    return out


def conflict_signature(issue):
    """Canonical conflict signature, independent of how many agents found it and which IDs they cited.

    type: numeric | temporal | precedence | other; parameter: shared content terms of the sides;
    values: the competing values (bounds that differ, months, limited object); ids: cited requirements.
    """
    from . import graph as G
    from .evidence import numbers
    proof = issue.proof or {}
    ids = set(ids_of(issue))
    quotes = [e['quote'] for e in issue.evidence_items] or list(issue.evidence_quotes)
    claim = issue.title + ' ' + issue.description
    if proof.get('type') == 'numeric':
        bounds = [set(map(_n, sd['range'])) for sd in proof['sides']]
        values = (bounds[0] ^ bounds[1]) or (bounds[0] | bounds[1])
        return {'type': 'numeric', 'values': values, 'all': bounds[0] | bounds[1], 'ids': ids,
                'parameter': set(proof.get('parameter') or []), 'unit': proof.get('unit')}
    if proof.get('type') == 'temporal':
        return {'type': 'temporal', 'values': {sd['month'] for sd in proof['sides']}, 'all': set(), 'ids': ids,
                'parameter': {proof.get('event')}, 'unit': None}
    if proof.get('type') == 'precedence':
        return {'type': 'precedence', 'values': {proof.get('object')}, 'all': set(), 'ids': ids, 'parameter': {proof.get('object')},
                'unit': None}
    nums = set(numbers(claim + ' ' + ' '.join(quotes)))
    terms = [G.terms(q) for q in quotes] or [set()]
    common = set.intersection(*terms) if len(terms) > 1 else terms[0]
    if len(nums) >= 2 and issue.category in CONFLICTS:
        return {'type': 'numeric', 'values': nums, 'all': nums, 'ids': ids, 'parameter': common, 'unit': None}
    return {'type': 'other', 'values': set(), 'all': set(), 'ids': ids, 'parameter': common, 'unit': None}


def _n(x):
    x = float(x)
    return str(int(x)) if x.is_integer() else str(x)


def same_conflict(a, b):
    """Same defect: same kind and competing values; different conflicts between the same requirements stay apart."""
    if a.category not in CONFLICTS or b.category not in CONFLICTS:
        return False
    sa, sb = conflict_signature(a), conflict_signature(b)
    shared_ids = sa['ids'] & sb['ids']
    if sa['type'] == 'numeric' and sb['type'] == 'numeric':
        small, big = (sa, sb) if len(sa['values']) <= len(sb['values']) else (sb, sa)
        values_match = len(small['values']) >= 2 and small['values'] <= big['all'] | big['values']
        related = bool(shared_ids) or bool(sa['parameter'] & sb['parameter'])
        return values_match and related
    if 'numeric' in (sa['type'], sb['type']):
        return False                                   # a numeric conflict and a different kind of conflict
    if sa['ids'] != sb['ids']:
        return bool(shared_ids) and sa['type'] == sb['type'] != 'other' and sa['values'] == sb['values']
    # Same requirements, no numeric difference: the same conflict unless two detectors proved different kinds.
    return sa['type'] == sb['type'] or 'other' in (sa['type'], sb['type'])


def merge_into(primary, dup):
    primary.provenance = list(dict.fromkeys(primary.provenance + [dup.id + ':' + dup.agent] + dup.provenance))
    if 'unresolved_rule_precedence' in (primary.category, dup.category):
        primary.category = 'unresolved_rule_precedence'   # the more precise classification wins
    if not primary.proof and dup.proof:
        primary.proof = dup.proof


STRENGTH = {'confirmed': 0, 'needs_review': 1, 'insufficient_context': 1, None: 2, 'rejected': 3, 'duplicate': 4}


def after_review(state):
    """Second pass after the reviewer: the same conflict found by several agents keeps one primary ID.

    The primary is the finding with the strongest verdict; the others become `duplicate` of it (IDs are not reused).
    Returns {duplicate_id: primary_id}.
    """
    out = {}
    live = [i for i in state.issues if not (i.review and i.review.get('verdict') == 'duplicate')]
    live.sort(key=lambda i: (STRENGTH.get((i.review or {}).get('verdict'), 2), i.id))
    kept = []
    for issue in live:
        twin = next((k for k in kept if same_conflict(issue, k)), None)
        if twin is None:
            kept.append(issue)
            continue
        merge_into(twin, issue)
        prev = (issue.review or {}).get('verdict')
        issue.review = dict(issue.review or {}, verdict='duplicate', duplicate_of=twin.id)
        issue.review.setdefault('adjustments', []).append(
            f'после рецензирования объединено с {twin.id}: тот же конфликт (вердикт до объединения: {prev})')
        out[issue.id] = twin.id
    return out


def _same_text(a, b):
    return SequenceMatcher(None, normalize(a.title + ' ' + a.description), normalize(b.title + ' ' + b.description)).ratio()


def run(state):
    """Returns {duplicate_id: kept_id}. Trims broad findings in place."""
    issues = sorted(state.issues, key=lambda i: (len(ids_of(i)), ORDER[i.severity.value], i.id))
    kept, aliases = [], {}
    for issue in issues:
        ids, mk = set(ids_of(issue)), markers(issue)
        twin = None
        for k in kept:
            kids, kmk = set(ids_of(k)), markers(k)
            if not ids or not kids:
                continue
            if issue.category in CONFLICTS and k.category in CONFLICTS:
                if same_conflict(issue, k):
                    twin = k
            elif ids == kids and (mk & kmk or (issue.category == k.category and _same_text(issue, k) >= 0.8)):
                twin = k
            if twin:
                break
        if twin:
            aliases[issue.id] = twin.id
            merge_into(twin, issue)
            continue
        # Broad finding covering defects already reported per requirement: trim covered requirements.
        if len(ids) >= 2 and issue.category not in CONFLICTS:
            covered = {}
            for k in kept:
                kids = set(ids_of(k))
                if len(kids) == 1 and kids <= ids and markers(k) & mk and k.category not in CONFLICTS:
                    covered[next(iter(kids))] = k.id
            if covered:
                rest = [r for r in ids_of(issue) if r not in covered]
                note = ', '.join(sorted(set(covered.values())))
                if not rest:
                    aliases[issue.id] = sorted(covered.values())[0]
                    continue
                issue.location = ', '.join(rest)
                issue.evidence_quotes = [q for q in issue.evidence_quotes
                                         if not any(normalize(q) in normalize(r.text) for r in state.requirements if r.id in covered)]
                issue.evidence_items = [e for e in issue.evidence_items if e.get('id') in rest]
                issue.description = f'Общее замечание сокращено: дефекты по другим пунктам уже описаны в {note}. ' + issue.description
                issue.provenance.append(f'trimmed:{note}')
        kept.append(issue)
    kept.sort(key=lambda i: i.id)
    state.issues = kept
    # Questions: one per defect, no repeats.
    seen, questions = [], []
    for q in state.questions:
        q.text = re.sub(r'\s*\[уточнить\]\s*', ' ', q.text).strip()
        q.issue_ids = list(dict.fromkeys(aliases.get(i, i) for i in q.issue_ids))
        if any(SequenceMatcher(None, normalize(q.text), normalize(s)).ratio() > 0.85 for s in seen):
            continue
        seen.append(q.text)
        questions.append(q)
    state.questions = questions
    return aliases
