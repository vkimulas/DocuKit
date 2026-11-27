"""v0.14 regression tests: one test (or more) per fix of the v0.14 prompt.

Real Gemini / Ollama are not called; providers are simulated with httpx.MockTransport.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from tz_agent import conflicts, review
from tz_agent.competition import audit, check_acceptance, decide, markdown, set_properties
from tz_agent.contest_core import CRITERIA, add
from tz_agent.llm import LLM, Provider, salvage_json
from tz_agent.models import AnalysisState, Issue, Severity

BENCH = Path(__file__).resolve().parents[1] / 'benchmark' / 'v13'
CARD = BENCH / 'docs' / 'cardalerts.md'
NEG = BENCH / 'docs' / 'scope_negatives.md'
CLOUD = Provider('cloud', 'https://cloud.example/v1', 'cloud-model', 'key')
CLOUD2 = Provider('cloud2', 'https://cloud2.example/v1', 'second-model', 'key')
LOCAL = Provider('local', 'http://localhost:11434/v1', 'qwen-test')


@pytest.fixture(autouse=True)
def env(monkeypatch):
    for k, v in {'LLM_CACHE': '0', 'LLM_MIN_INTERVAL': '0', 'LLM_RETRIES': '0', 'LLM_MAX_CALLS': '200',
                 'FORCE_OFFLINE': '0'}.items():
        monkeypatch.setenv(k, v)


def payload_of(req):
    body = json.loads(req.content)
    return json.loads(body['messages'][1]['content'].split('\n/no_think')[0])


def ok(content, tokens=100):
    return httpx.Response(200, json={'choices': [{'message': {'content': json.dumps(content, ensure_ascii=False)}}],
                                     'usage': {'total_tokens': tokens}})


def broken(tokens=50):
    return httpx.Response(200, json={'choices': [{'message': {'content': 'not json at all'}}], 'usage': {'total_tokens': tokens}})


def verdicts(ids, **crit):
    return [{'id': i, 'testability': 'needs_clarification', 'reason': 'Оценка модели.',
             'criteria': {k: crit.get(k, 'ok') for k in CRITERIA}} for i in ids]


def confirm(i, **kw):
    out = {'issue_id': i['issue_id'], 'verdict': 'confirmed', 'evidence_valid': True, 'semantic_claim_valid': True,
           'context_checked': True, 'contradicting_requirement_ids': [], 'duplicate_of': '',
           'severity_recommendation': i['severity'], 'explanation': 'Цитаты доказывают дефект.', 'required_clarification': ''}
    out.update(kw)
    return out


def handler(global_=None, individual=None, pairs=None, critic=None, log=None):
    def h(req):
        p = payload_of(req)
        if log is not None:
            log.append((req.url.host, p))
        if 'registry' in p:
            return global_(p) if global_ else ok([])
        if 'pairs' in p:
            return pairs(p) if pairs else ok([{'pair': x['pair'], 'conflict': False, 'exception_declared': False} for x in p['pairs']])
        if 'requirements' in p:
            if individual:
                return individual(p)
            if p.get('mode') == 'findings_only':
                return ok({'findings': []})
            return ok({'verdicts': verdicts([r['id'] for r in p['requirements']]), 'findings': []})
        return ok([critic(i) if critic else confirm(i) for i in p['issues']])
    return h


def run(path, h, routes=(CLOUD,)):
    llm = LLM(routes=list(routes), transport=httpx.MockTransport(h))
    try:
        return audit(path, orch=SimpleNamespace(llm=llm)), llm
    finally:
        llm.close()


def kind_of(p):
    if 'registry' in p:
        return 'global'
    if 'pairs' in p:
        return 'pairs'
    if 'requirements' in p:
        return 'individual'
    return 'critic'


# ---- §1 Global budget -------------------------------------------------------------------------------------------

def test_global_retried_after_individual_when_budget_remains(monkeypatch):
    monkeypatch.setenv('LLM_GLOBAL_ATTEMPTS', '1')
    log, calls = [], {'n': 0}

    def g(p):
        calls['n'] += 1
        return broken() if calls['n'] == 1 else ok([])
    d, _ = run(CARD, handler(global_=g, log=log))
    order = [kind_of(p) for _, p in log]
    assert order.count('global') == 2
    assert order.index('individual') < len(order) - 1 - order[::-1].index('global')   # second global after individual
    assert d['coverage']['global_checked'] is True


def test_global_split_into_related_groups(monkeypatch):
    monkeypatch.setenv('LLM_GLOBAL_ATTEMPTS', '4')

    def g(p):   # the whole set never succeeds (e.g. too large for the model), halves do
        return broken() if len(p['registry']) == 21 else ok([])
    d, _ = run(CARD, handler(global_=g))
    cov = d['coverage']
    assert cov['global_groups_total'] == 2 and cov['global_groups_done'] == 2 and cov['global_checked'] is True
    groups = d['diagnostics']['global_groups']
    assert sorted(x for grp in groups for x in grp['ids']) == sorted(r['id'] for r in d['requirements'])


def test_global_never_finished_with_unused_budget(monkeypatch):
    monkeypatch.setenv('LLM_GLOBAL_ATTEMPTS', '2')
    monkeypatch.setenv('LLM_MAX_CALLS', '60')
    d, llm = run(CARD, handler(global_=lambda p: broken()))
    assert d['coverage']['global_checked'] is False and d['summary']['partial']
    # every logical global attempt was spent: 2 before individual + 2 in the second chance (on split groups)
    assert sum(1 for e in llm.events if e['stage'] == 'global') >= 4


# ---- §2 Precedence conflicts -----------------------------------------------------------------------------------

def reject_conflicts(i, **kw):
    if i['category'] in ('contradiction', 'unresolved_rule_precedence'):
        return confirm(i, verdict='rejected', semantic_claim_valid=False, explanation='Это исключение.', **kw)
    return confirm(i)


def test_rejected_precedence_conflict_without_exception_quote_needs_review():
    d, _ = run(CARD, handler(critic=reject_conflicts))
    f = next(x for x in d['findings'] if x['category'] == 'unresolved_rule_precedence')
    assert f['tier'] == 'candidate' and f['review'].get('unresolved_precedence')
    assert 'Какое правило имеет приоритет' in ' '.join(f['questions'])
    assert 'Приоритет правил не определён' in markdown(d)


def test_override_wording_alone_does_not_resolve_precedence():
    # v0.15 (§2): «даже если …» states the exception rule itself, not which rule wins -> stays open for the customer.
    quote = 'даже если в этом месяце уведомление уже отправлялось'
    d, _ = run(CARD, handler(critic=lambda i: reject_conflicts(i, exception_explicit=True, exception_quote=quote)
                             if i['category'] == 'unresolved_rule_precedence' else confirm(i)))
    f = next(x for x in d['findings'] if x['category'] == 'unresolved_rule_precedence')
    assert f['tier'] == 'candidate' and f['review'].get('unresolved_precedence')


def test_rejection_with_invented_exception_quote_needs_review():
    d, _ = run(CARD, handler(critic=lambda i: reject_conflicts(i, exception_explicit=True, exception_quote='кроме случаев снижения порога')
                             if i['category'] == 'unresolved_rule_precedence' else confirm(i)))
    f = next(x for x in d['findings'] if x['category'] == 'unresolved_rule_precedence')
    assert f['tier'] == 'candidate'


def test_rejected_conflict_gets_second_opinion_and_disagreement_stays_open():
    quote = 'даже если в этом месяце уведомление уже отправлялось'
    hosts = []

    def h(req):
        p = payload_of(req)
        if 'issues' in p:
            hosts.append(req.url.host)
            if req.url.host == 'cloud2.example':
                return ok([confirm(i) for i in p['issues']])
            return ok([reject_conflicts(i, exception_explicit=True, exception_quote=quote) for i in p['issues']])
        return handler()(req)
    d, _ = run(CARD, h, routes=(CLOUD, CLOUD2))
    f = next(x for x in d['findings'] if x['category'] == 'unresolved_rule_precedence')
    assert 'cloud2.example' in hosts
    assert f['tier'] == 'candidate' and f['review'].get('second_opinion', {}).get('verdict') == 'confirmed'


# ---- §3 Pair completeness --------------------------------------------------------------------------------------

def test_pairs_tracked_and_only_unchecked_retried():
    sent = []

    def pairs(p):
        keys = [(x['a'], x['b']) for x in p['pairs']]
        sent.append(keys)
        first = len(sent) == 1
        return ok([{'pair': x['pair'], 'conflict': False} for x in p['pairs'][: (1 if first else None)]])
    d, _ = run(CARD, handler(pairs=pairs))
    assert len(sent) >= 2
    answered_first = set(sent[0][:1])
    assert not answered_first & {k for call in sent[1:] for k in call}
    recs = d['diagnostics']['pairs']
    assert recs and all(r['status'] in ('checked', 'deterministic') for r in recs)
    assert all({'a', 'b', 'status', 'result', 'model', 'reason', 'evidence', 'attempts'} <= set(r) for r in recs)
    assert d['coverage']['pairs_done'] == d['coverage']['pairs_selected']


def test_unchecked_pairs_make_run_partial_and_are_named():
    d, _ = run(CARD, handler(pairs=lambda p: ok([])))
    cov = d['coverage']
    assert cov['pairs_open'] and d['summary']['partial']
    md = markdown(d)
    assert 'Непроверенные пары' in md and 'не все связи' in md
    assert any(r['status'] == 'failed' and r['attempts'] >= 2 for r in d['diagnostics']['pairs'])
    rows = {r['property']: r for r in d['set_properties']}
    assert rows['Непротиворечивость']['status'] != 'нарушений не найдено'


# ---- §4 Local model reliability --------------------------------------------------------------------------------

def test_ollama_native_schema_wrapper_and_unwrap(monkeypatch):
    monkeypatch.setenv('OLLAMA_NATIVE', '1')
    llm_seen = []

    def h(req):
        body = json.loads(req.content)
        llm_seen.append(body)
        assert req.url.path == '/api/chat'
        return httpx.Response(200, json={'message': {'content': json.dumps({'items': [{'x': 1}]})}, 'done_reason': 'stop',
                                         'prompt_eval_count': 10, 'eval_count': 5, 'load_duration': 2e9, 'eval_duration': 1e9})
    llm = LLM(routes=[LOCAL], transport=httpx.MockTransport(h))
    try:
        llm.stage = 'global'
        out = llm._request('s', json.dumps({'registry': [{'id': 'REQ-001', 'text': 't'}], 'outline': []}), as_json=True)
    finally:
        llm.close()
    fmt = llm_seen[0]['format']
    assert isinstance(fmt, dict) and fmt['type'] == 'object' and fmt['properties']['items']['type'] == 'array'
    assert out == [{'x': 1}]
    ev = llm.events[-1]
    assert ev.get('load_s') == 2.0 and ev.get('gen_s') == 1.0 and ev.get('tokens') == 15


def test_salvage_keeps_complete_elements():
    assert salvage_json('[{"a": 1}, {"b": 2}, {"c": ') == [{'a': 1}, {'b': 2}]
    assert salvage_json('{"verdicts": [{"id": "REQ-001"}, {"id": "REQ-0') == {'verdicts': [{'id': 'REQ-001'}]}
    assert salvage_json('garbage') is None


def test_salvaged_individual_answer_is_partial_and_missing_ids_rerequested():
    asked = []

    def individual(p):
        ids = [r['id'] for r in p['requirements']]
        asked.append(ids)
        if p.get('mode') == 'findings_only':
            return ok({'findings': []})
        if len(asked) == 1:   # truncated answer: only the first verdict survives
            full = json.dumps({'verdicts': verdicts(ids), 'findings': []}, ensure_ascii=False)
            cut = full.index('}}', full.index('"criteria"')) + 3
            return httpx.Response(200, json={'choices': [{'message': {'content': full[:cut]}, 'finish_reason': 'length'}],
                                             'usage': {'total_tokens': 80}})
        return ok({'verdicts': verdicts(ids), 'findings': []})
    d, llm = run(CARD, handler(individual=individual))
    assert any(e['status'] == 'salvaged' for e in llm.events)
    first = asked[0]
    assert d['coverage']['individual_checked'] == d['coverage']['individual_total']
    assert any(first[1] in call for call in asked[1:])


def test_timeout_shrinks_local_batches(monkeypatch):
    monkeypatch.setenv('LLM_BATCH_SIZE_LOCAL', '6')
    monkeypatch.setenv('LLM_BATCH_CHARS_LOCAL', '100000')
    sizes = []

    def h(req):
        p = payload_of(req)
        if 'requirements' in p and 'pairs' not in p:
            sizes.append(len(p['requirements']))
            if len(p['requirements']) > 3:
                raise httpx.ReadTimeout('slow', request=req)
        return handler()(req)
    d, llm = run(CARD, h, routes=(LOCAL,))
    assert sizes[0] == 6 and max(sizes[1:]) <= 3
    assert sum(1 for e in llm.events if 'Timeout' in e['status']) <= 2   # shrink instead of repeating huge batches
    assert d['coverage']['individual_checked'] == d['coverage']['individual_total']


def test_context_size_check_splits_batches(monkeypatch):
    monkeypatch.setenv('OLLAMA_NUM_CTX', '2048')
    monkeypatch.setenv('LLM_BATCH_SIZE_LOCAL', '6')
    monkeypatch.setenv('LLM_BATCH_CHARS_LOCAL', '100000')
    sizes = []

    def h(req):
        p = payload_of(req)
        if 'requirements' in p and 'pairs' not in p:
            sizes.append(len(p['requirements']))
        return handler()(req)
    d, _ = run(CARD, h, routes=(LOCAL,))
    assert sizes and max(sizes) < 6
    assert any('не помещается в контекст' in t for t in d['trace'])


def test_separate_cloud_and_local_timeouts(monkeypatch):
    monkeypatch.setenv('LLM_TIMEOUT_CLOUD', '30')
    monkeypatch.setenv('LLM_TIMEOUT_LOCAL', '240')
    llm = LLM(routes=[CLOUD])
    try:
        assert llm.timeout_cloud == 30 and llm.timeout_local == 240
    finally:
        llm.close()


# ---- §5 Matrix ↔ findings ------------------------------------------------------------------------------------

def test_matrix_shows_findings_without_model():
    import os
    os.environ['FORCE_OFFLINE'] = '1'
    try:
        d, _ = run(CARD, handler(), routes=())
    finally:
        os.environ['FORCE_OFFLINE'] = '0'
    by = {r['id']: r for r in d['requirements']}
    vague = next(r for r in d['requirements'] if 'быстр' in r['text'].lower())
    assert vague['criteria'].get('unambiguous') == 'defect' and vague['criteria'].get('verifiable') == 'defect'
    for r in d['requirements']:
        if r['issues']:
            assert any(v == 'defect' for v in r['criteria'].values()), r['id']
    md = markdown(d)
    row = next(l for l in md.splitlines() if l.startswith(f"| {vague['id']} | ") and 'Однозначность' in l)
    assert 'Проверяемость' in row


def test_matrix_two_way_no_unrelated_criteria():
    def individual(p):
        ids = [r['id'] for r in p['requirements']]
        if p.get('mode') == 'findings_only':
            return ok({'findings': []})
        # the model marks "conforming" for every requirement and misses the real defects
        return ok({'verdicts': verdicts(ids, conforming='defect'), 'findings': []})
    d, _ = run(CARD, handler(individual=individual))
    for r in d['requirements']:
        if any(f['category'] == 'contradiction' for f in d['findings'] if f['id'] in r['issues']):
            assert 'conforming' in r['unlinked_defects']          # shown as a hypothesis, not linked to the conflict
            assert r['criteria'].get('correct') == 'defect'       # the conflict marks "correct"
    vague = next(r for r in d['requirements'] if 'быстр' in r['text'].lower())
    assert vague['criteria']['unambiguous'] == 'defect' and vague['criteria']['verifiable'] == 'defect'


# ---- §6 Acceptance criteria -----------------------------------------------------------------------------------

def test_acceptance_rejects_invented_content():
    text = 'Система отправляет уведомление о достижении порога расходов.'
    assert check_acceptance({'given': 'порог расходов задан', 'when': 'расходы достигли порога',
                             'then': 'система отправляет уведомление'}, text) == ''
    assert 'числа' in check_acceptance({'given': 'порог 5000', 'when': 'расходы достигли порога',
                                        'then': 'уведомление за 5 минут'}, text)
    assert 'ограничение' in check_acceptance({'given': 'порог задан', 'when': 'расходы достигли порога',
                                              'then': 'отправляется не более одного уведомления'}, text)


def test_acceptance_alternatives_for_conflicting_requirements():
    def individual(p):
        ids = [r['id'] for r in p['requirements']]
        if p.get('mode') == 'findings_only':
            return ok({'findings': []})
        vs = [dict(v, testability='testable', acceptance={'given': 'карта активна', 'when': 'клиент выполняет действие',
                                                          'then': 'через 5 минут приходит SMS'}) for v in verdicts(ids)]
        return ok({'verdicts': vs, 'findings': []})
    d, _ = run(CARD, handler(individual=individual))
    for r in d['requirements']:
        assert not r['acceptance_draft']                         # invented "5 минут"/SMS everywhere -> rejected
        assert r['acceptance_reason']
    conflicted = [r for r in d['requirements'] if r['acceptance_alternatives']]
    assert conflicted and all(len(r['acceptance_alternatives']) >= 2 for r in conflicted)
    assert 'зависящие от решения заказчика' in markdown(d)


# ---- §7 Severity ----------------------------------------------------------------------------------------------

def test_vague_functional_requirement_not_downgraded_without_reason():
    d, _ = run(CARD, handler(critic=lambda i: confirm(i, severity_recommendation='minor')))
    f = next(x for x in d['findings'] if 'быстр' in x['title'].lower())
    assert f['severity'] == 'major'


def test_severity_change_with_reason_is_applied():
    d, _ = run(CARD, handler(critic=lambda i: confirm(i, severity_recommendation='critical',
                                                      severity_reason='финансовые последствия: клиент не узнает о списании')
                             if 'быстр' in i['title'].lower() else confirm(i)))
    f = next(x for x in d['findings'] if 'быстр' in x['title'].lower())
    assert f['severity'] == 'critical' and f['review'].get('severity_reason')


# ---- §8 Detector false positives ---------------------------------------------------------------------------------

def test_detectors_keep_cardalerts_and_skip_scope_negatives():
    import os
    os.environ['FORCE_OFFLINE'] = '1'
    try:
        card, _ = run(CARD, handler(), routes=())
        neg, _ = run(NEG, handler(), routes=())
    finally:
        os.environ['FORCE_OFFLINE'] = '0'
    assert len([f for f in card['findings'] if f['tier'] in ('confirmed', 'candidate')]) == 5
    assert not [f for f in neg['findings'] if f['category'] in ('contradiction', 'unresolved_rule_precedence')]


def test_scope_facets():
    assert conflicts.different_scope('Сумма одного пополнения кошелька', 'Сумма одного вывода средств')
    assert conflicts.different_scope('Для физических лиц сумма перевода', 'Для юридических лиц сумма перевода')
    assert not conflicts.different_scope('Порог расходов по карте', 'Параметр threshold порога расходов')
    assert conflicts.limited_object('Не допускается более трёх заявлений в сутки.') == conflicts.G.stem('заявлений')


# ---- §9 Evidence barrier ------------------------------------------------------------------------------------------

def test_evidence_barrier_blocks_confirmation_without_quotes():
    texts = {'REQ-001': 'Система должна отправлять уведомление.', 'REQ-002': 'Уведомление отправляется не чаще раза в день.'}
    issue = Issue(agent='t', category='contradiction', severity=Severity.major, title='t', description='d',
                  location='REQ-001, REQ-002', evidence='REQ-001, REQ-002')
    issue.evidence_items = [{'id': 'REQ-001', 'quote': 'отправлять уведомление'}]
    assert review.evidence_gate(issue, texts)[0] == 'needs_review'      # only one side quoted
    issue.evidence_items = [{'id': 'REQ-001', 'quote': 'отправлять уведомление'},
                            {'id': 'REQ-002', 'quote': 'не чаще раза в неделю'}]
    assert review.evidence_gate(issue, texts)[0] == 'needs_review'      # quote does not match the source
    issue.evidence_items = [{'id': 'REQ-001', 'quote': 'отправлять уведомление'},
                            {'id': 'REQ-002', 'quote': 'не чаще раза в день'}]
    assert review.evidence_gate(issue, texts)[0] == 'confirmed'
    issue.evidence_source = 'ids_only'
    assert review.evidence_gate(issue, texts)[0] == 'needs_review'      # IDs without quotes can never be confirmed


# ---- §10 Diagnostics consistency ----------------------------------------------------------------------------------

def test_token_totals_consistent_with_invalid_and_timeouts():
    state = {'n': 0}

    def h(req):
        p = payload_of(req)
        state['n'] += 1
        if 'registry' in p and state['n'] == 1:
            return broken(tokens=777)
        if 'pairs' in p and state['n'] % 2:
            raise httpx.ReadTimeout('slow', request=req)
        return handler()(req)
    d, llm = run(CARD, h)
    diag = d['diagnostics']['llm']
    tot = diag['total']
    assert d['passport']['tokens'] == tot['tokens'] == llm.tokens
    assert sum(v['tokens'] for v in diag['by_model'].values()) == tot['tokens']
    assert sum(v['tokens'] for v in diag['by_stage'].values()) == tot['tokens']
    assert tot['tokens'] == tot['tokens_ok'] + tot['tokens_invalid'] and tot['tokens_invalid'] >= 777
    assert tot['physical_requests'] >= tot['logical_tasks'] - 0 and tot['physical_requests'] == sum(v['calls'] for v in diag['by_model'].values())
    md = markdown(d)
    assert 'невалидные' in md and 'Токены паспорта' in md


# ---- §11 Report ----------------------------------------------------------------------------------------------------

def test_set_properties_priority_and_versioning():
    reqs = [{'id': 'REQ-001', 'text': 'Система хранит данные.', 'criteria': {}, 'source': None, 'kind': 'functional'}]
    rows = {r['property']: r for r in set_properties('Версия: 1.2\nТребования', reqs, [], [], {}, True)}
    assert rows['Ранжирование по важности']['status'] == 'требует оценки применимости'
    assert rows['Изменяемость и управление версиями']['status'] == 'частично'
    rows = {r['property']: r for r in set_properties('Версия: 1.2\nИстория изменений: ...', reqs, [], [], {}, True)}
    assert rows['Изменяемость и управление версиями']['status'] == 'нарушений не найдено'


def test_independent_sections_need_checked_relations():
    def req(rid, sec, sel, chk):
        return {'id': rid, 'section': sec, 'status': 'complete', 'relations': {'selected': sel, 'checked': chk},
                'source': {'line': 1}, 'criteria': {}}
    reqs = [req('REQ-001', 'A', 1, 1), req('REQ-002', 'B', 2, 1), req('REQ-003', 'C', 0, 0)]
    blocking = {'id': 'ISS-001', 'category': 'contradiction', 'tier': 'confirmed', 'severity': 'critical', 'blocking': True,
                'requirement_ids': ['REQ-001'], 'status': 'подтверждено'}
    cov = {'global_checked': True, 'individual_checked': 3, 'individual_total': 3}
    summary = {'requirements': 3, 'located': 3, 'empty_pages': []}
    dec = decide(reqs, [blocking], cov, summary, False)
    assert dec['code'] == 'NOT_READY'
    assert dec['independent_sections'] == ['C'] and dec['unverified_sections'] == ['B']


def test_no_old_version_strings_in_ui():
    root = Path(__file__).resolve().parents[1]
    for p in [root / 'server.py', *(x for x in (root / 'web').glob('*.*') if x.suffix in ('.html', '.js', '.css'))]:
        text = p.read_text(encoding='utf8')
        assert not any(v in text for v in ('0.11', '0.12', '0.13', '0.14')), p


# ---- §12 Benchmark ----------------------------------------------------------------------------------------------

def test_benchmark_matching_is_one_to_one():
    import importlib.util
    spec = importlib.util.spec_from_file_location('bench', BENCH / 'run.py')
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    labels = [{'id': 'L1'}, {'id': 'L2'}]
    one = [{'id': 'F1'}]
    assert len(bench.one_to_one(labels, one, lambda l, f: True)) == 1
    two = [{'id': 'F1'}, {'id': 'F2'}]
    # F1 fits both labels, F2 only L1: the matching must still cover both labels
    fits = lambda l, f: f['id'] == 'F1' or l['id'] == 'L1'
    m = bench.one_to_one(labels, two, fits)
    assert len(m) == 2 and len(set(m.values())) == 2
