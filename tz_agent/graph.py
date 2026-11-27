"""Requirement relation graph (v0.13).

Builds typed, *hypothetical* links between requirements from shared terms, numbers
and linguistic markers. The graph is used to:
  * choose compact related context for LLM calls instead of the whole document;
  * propose candidate pairs/groups for the dedicated conflict stage;
  * search the document before accepting "information is missing" claims.

Nothing here is document-specific. Edges are hypotheses until a conflict
detector or the LLM confirms them (`confirmed=True`).
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher

EDGE_TYPES = {
    'depends_on': 'зависит от', 'refines': 'уточняет', 'contradicts': 'противоречит',
    'duplicates': 'дублирует', 'validates': 'проверяет', 'implements': 'реализует',
    'constrains': 'ограничивает', 'defines': 'определяет', 'exception_to': 'является исключением',
}

STOP = set('''этот этого этой этих также может могут должен должна должно должны который которая которое
которые когда если даже после перед через более менее только каждый каждой каждого любой любого всех
всего такой такие такое один одна одно одного одной два двух при для без или либо как что это так
быть было были будет будут есть нет него неё них ним ней она они оно его ее их там здесь
система системы систему сервис сервиса клиент клиента клиенту требование требования'''.split())
WORD = re.compile(r'[A-Za-zА-Яа-яЁё][A-Za-zА-Яа-яЁё_\-]{3,}')
NUMBER = re.compile(r'(?<![\w.])(\d{1,3}(?:[  ]\d{3})+|\d+(?:[.,]\d+)?)(?![\w])')
ID_REF = re.compile(r'\b([A-Za-zА-Яа-яЁё]{1,6}-\d{1,3}(?:\.\d+)*)\b')
LIMIT = re.compile(r'не\s+более|не\s+больше|не\s+чаще|максимум|не\s+превыша|только\s+од(?:ин|но|на)|'
                   r'не\s+допуска|запрещ|никогда|ни\s+при\s+каких|исключительно|единственн', re.I)
OVERRIDE = re.compile(r'даже\s+если|независимо\s+от|несмотря\s+на|в\s+любом\s+случае|в\s+том\s+числе\s+если|'
                      r'вне\s+зависимости|повторно\s+отправ|повторн\w+\s+уведом', re.I)
DEFINE = re.compile(r'\s—\s*это\b|\bозначает\b|\bпонимается\b|\bсчитается\b|\bопределяется\b|\bидентифицир', re.I)


ENDINGS = sorted('ями ами ого его ому ему ыми ими ых их ая яя ое ее ой ей ий ый ую юю ом ем ам ям ах ях ов ев '
                 'ия ие ья ье ы и а я о е у ю ь й'.split(), key=len, reverse=True)


def stem(word: str) -> str:
    """Light Russian stemmer: strip one inflection ending, then cap the length."""
    w = word.casefold().replace('ё', 'е')
    if re.fullmatch(r'[a-z_\-0-9]+', w):
        return w
    for e in ENDINGS:
        if w.endswith(e) and len(w) - len(e) >= 4:
            w = w[:-len(e)]
            break
    return w[:6]


def terms(text: str) -> set[str]:
    out = set()
    for w in WORD.findall(text):
        s = stem(w)
        if s not in STOP and w.casefold() not in STOP:
            out.add(s)
    return out


def numbers(text: str) -> list[float]:
    vals = []
    for m in NUMBER.finditer(text):
        try:
            vals.append(float(m.group(1).replace(' ', '').replace(' ', '').replace(',', '.')))
        except ValueError:
            pass
    return vals


def kind_of(section: str, text: str) -> str:
    s = section.casefold()
    t = text.lstrip('*-• ').casefold()
    if re.search(r'критери\w*\s+при[её]м|acceptance', s) or re.match(r'\**(ac|кп)-\d', t):
        return 'acceptance'
    if re.search(r'нефункцион|non-?functional', s) or re.match(r'\**(n|nfr|нф)-\d', t):
        return 'nfr'
    if re.search(r'\bapi\b|rest|\b(get|put|post|patch|delete)\b|параметр|статус|ответ|запрос|endpoint', s):
        return 'api'
    if re.search(r'функцион|functional|бизнес-правил|правил', s) or re.match(r'\**(f|ф|fr)-\d', t):
        return 'functional'
    if re.search(r'цел|назначен|границ|scope', s):
        return 'goal'
    if re.search(r'данн|data', s):
        return 'data'
    return 'other'


@dataclass
class Edge:
    src: str
    dst: str
    type: str
    basis: str
    confirmed: bool = False


@dataclass
class Graph:
    nodes: dict = field(default_factory=dict)     # id -> {text, section, kind, terms, numbers, doc_id}
    edges: list = field(default_factory=list)
    _score: dict = field(default_factory=dict)

    def add(self, src, dst, type_, basis, confirmed=False):
        if src == dst:
            return
        for e in self.edges:
            if e.src == src and e.dst == dst and e.type == type_:
                e.confirmed = e.confirmed or confirmed
                return
        self.edges.append(Edge(src, dst, type_, basis, confirmed))

    def score(self, a, b):
        return self._score.get((a, b)) or self._score.get((b, a)) or 0.0

    def neighbors(self, rid, k=5):
        linked = {e.dst if e.src == rid else e.src for e in self.edges if rid in (e.src, e.dst)}
        ranked = sorted((x for x in self.nodes if x != rid), key=lambda x: (-(x in linked), -self.score(rid, x)))
        return [x for x in ranked if x in linked or self.score(rid, x) > 0][:k]

    def edges_of(self, rid):
        return [e for e in self.edges if rid in (e.src, e.dst)]

    def search(self, query_terms, exclude=()):
        """Requirements that mention all (or most) of the given terms: used for absence claims."""
        q = {stem(t) for t in query_terms if len(t) >= 3}
        if not q:
            return []
        hits = []
        for rid, n in self.nodes.items():
            if rid in exclude:
                continue
            common = q & n['terms']
            if common and len(common) >= max(1, math.ceil(len(q) * 0.6)):
                hits.append((len(common), rid))
        return [rid for _, rid in sorted(hits, reverse=True)]

    def to_json(self):
        return [{'src': e.src, 'dst': e.dst, 'type': e.type, 'basis': e.basis,
                 'status': 'подтверждено' if e.confirmed else 'гипотеза'} for e in self.edges]


def build(state) -> Graph:
    titles = {s.id: s.title for s in state.sections}
    g = Graph()
    for r in state.requirements:
        section = titles.get(r.section_id, '')
        m = re.match(r'^\s*(?:[-*•]\s*)?\**([A-Za-zА-Яа-яЁё]{1,6}-\d{1,3}(?:\.\d+)*)', r.text)
        g.nodes[r.id] = {'text': r.text, 'section': section, 'kind': kind_of(section, r.text),
                         'terms': terms(r.text), 'numbers': numbers(r.text), 'doc_id': m.group(1) if m else None}
    ids = list(g.nodes)
    df = Counter(t for n in g.nodes.values() for t in n['terms'])
    total = max(1, len(ids))
    idf = {t: math.log(1 + total / c) for t, c in df.items()}
    # Inverted index: only pairs that share at least one term are scored (no full quadratic scan on large docs).
    index = defaultdict(set)
    for rid, n in g.nodes.items():
        for t in n['terms']:
            if df[t] <= max(3, total * 0.8):   # near-ubiquitous terms do not create links
                index[t].add(rid)
    pair_terms = defaultdict(float)
    for t, rids in index.items():
        rids = sorted(rids)
        for i, a in enumerate(rids):
            for b in rids[i + 1:]:
                pair_terms[(a, b)] += idf[t]
    for (a, b), s in pair_terms.items():
        na, nb = g.nodes[a], g.nodes[b]
        norm = math.sqrt(sum(idf[t] for t in na['terms']) * sum(idf[t] for t in nb['terms'])) or 1
        g._score[(a, b)] = s / norm
    by_doc_id = {n['doc_id']: rid for rid, n in g.nodes.items() if n['doc_id']}
    for rid, n in g.nodes.items():
        for ref in ID_REF.findall(n['text']):
            if ref in by_doc_id and by_doc_id[ref] != rid and ref != n['doc_id']:
                g.add(rid, by_doc_id[ref], 'depends_on', f'явная ссылка на {ref}', True)
    for (a, b), s in g._score.items():
        if s < 0.12:
            continue
        na, nb = g.nodes[a], g.nodes[b]
        ka, kb = na['kind'], nb['kind']
        if SequenceMatcher(None, na['text'].casefold(), nb['text'].casefold()).ratio() > 0.85:
            g.add(a, b, 'duplicates', 'почти совпадающий текст')
        for x, y, kx, ky in ((a, b, ka, kb), (b, a, kb, ka)):
            nx, ny = g.nodes[x], g.nodes[y]
            if kx == 'acceptance' and ky in ('functional', 'api', 'nfr', 'data'):
                g.add(x, y, 'validates', 'общие сущности критерия приёмки и требования')
            elif kx == 'api' and ky == 'functional':
                g.add(x, y, 'implements', 'общие сущности контракта и функции')
            elif kx == 'nfr' and ky in ('functional', 'api'):
                g.add(x, y, 'constrains', 'характеристика относится к той же сущности')
            if OVERRIDE.search(nx['text']) and LIMIT.search(ny['text']):
                g.add(x, y, 'exception_to', 'маркер исключения против абсолютного ограничения')
            if DEFINE.search(nx['text']) and kx != 'acceptance':
                g.add(x, y, 'defines', 'формулировка-определение общей сущности')
        if ka == kb and na['section'] == nb['section'] and s >= 0.25:
            g.add(b, a, 'refines', 'тот же раздел и общие сущности')
    return g


def conflict_candidates(g: Graph, limit=30):
    """Pairs worth a focused contradiction check, best first. Bounded, not quadratic."""
    scored = []
    for (a, b), s in g._score.items():
        if s < 0.12:
            continue
        na, nb = g.nodes[a], g.nodes[b]
        bonus = 0.0
        types = {e.type for e in g.edges if {e.src, e.dst} == {a, b}}
        if 'exception_to' in types:
            bonus += 0.6
        if types & {'validates', 'implements', 'constrains'}:
            bonus += 0.2
        if na['numbers'] and nb['numbers']:
            bonus += 0.15
        if 'duplicates' in types:
            bonus -= 0.3   # duplicates are handled separately; not a logical conflict by themselves
        scored.append((s + bonus, a, b))
    scored.sort(reverse=True)
    out, per = [], Counter()
    for _, a, b in scored:
        if per[a] >= 4 or per[b] >= 4:
            continue
        out.append((a, b))
        per[a] += 1
        per[b] += 1
        if len(out) >= limit:
            break
    return out
