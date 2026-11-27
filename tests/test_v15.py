"""v0.15 regression tests: decision-making, evidence, de-duplication, IDs, acceptance criteria, global completeness.

Independent documents are used (library, clinic, inline texts), not only CardAlerts. Providers are simulated with
httpx.MockTransport: these tests check the agent's logic, not the quality of real Gemini / Qwen answers.
"""
import json
from pathlib import Path

import httpx
import pytest

from tz_agent import dedupe, review
from tz_agent.competition import check_acceptance, decide, markdown
from tz_agent.evidence import side_problems
from tz_agent.models import Issue, Severity

from test_v14 import CLOUD, CLOUD2, LOCAL, confirm, handler, ok, payload_of, run, verdicts

BENCH = Path(__file__).resolve().parents[1] / 'benchmark' / 'v13'
LIB = BENCH / 'docs' / 'library_loans.md'          # R-1..R-6, API days, AC-1/AC-2
CLINIC = BENCH / 'docs' / 'clinic_booking.md'      # B-01..B-05, API duration, AC-01
CARD = BENCH / 'docs' / 'cardalerts.md'


@pytest.fixture(autouse=True)
def env(monkeypatch):
    for k, v in {'LLM_CACHE': '0', 'LLM_MIN_INTERVAL': '0', 'LLM_RETRIES': '0', 'LLM_MAX_CALLS': '200',
                 'FORCE_OFFLINE': '0'}.items():
        monkeypatch.setenv(k, v)


def find(d, pred):
    return next(f for f in d['findings'] if pred(f))


def conflict_issue(ids, quotes, title='Противоречие', description='', category='contradiction', proof=None):
    i = Issue(agent='global+llm', category=category, severity=Severity.major, title=title, description=description,
              location=', '.join(ids), evidence_source='model')
    i.evidence_items = [{'id': a, 'quote': q, 'source': 'model'} for a, q in zip(ids, quotes)]
    i.proof = proof
    return i


SELF_CONFIRMING = {'rule_a': {'id': 'A', 'quote': '', 'outcome': 'учитывается в одном месяце'},
                   'rule_b': {'id': 'B', 'quote': '', 'outcome': 'учитывается в другом месяце'},
                   'shared_scope': True, 'compatible': False, 'scenario': 'событие на границе месяцев'}


# ---- §1 A rejection whose own argument confirms the conflict ----------------------------------------------------

def test_rejection_that_confirms_deterministic_conflict_is_overruled():
    def critic(i):
        if 'Правило периода' in i['title']:
            return confirm(i, verdict='rejected', semantic_claim_valid=False,
                           explanation='Пени считаются по моменту возврата книги, а не регистрации — это разные события.',
                           conflict_analysis=dict(SELF_CONFIRMING, resolution={'kind': 'scope', 'quote': 'по дате возврата книги'}))
        return confirm(i)
    d, _ = run(LIB, handler(critic=critic))
    f = find(d, lambda f: 'Правило периода' in f['title'])
    assert f['tier'] == 'confirmed'
    assert any('детерминированной проверке' in a for a in f['review']['adjustments'])
    assert 'Программная проверка решения рецензента' in markdown(d)


def test_self_confirming_rejection_of_model_conflict_stays_open():
    texts = {'REQ-001': 'Отчёт формируется в 9:00 по времени Алматы.', 'REQ-002': 'Отчёт формируется в 9:00 по UTC.'}
    issue = conflict_issue(['REQ-001', 'REQ-002'], ['по времени Алматы', 'по UTC'], 'Разные часовые пояса отчёта')
    item = confirm({'issue_id': 'ISS-001', 'severity': 'major'}, verdict='rejected', semantic_claim_valid=False,
                   conflict_analysis=dict(SELF_CONFIRMING, resolution={'kind': 'scope', 'quote': 'по UTC'}))
    r = review.reconcile(item, issue, {'ISS-001'}, False, texts)
    assert r['verdict'] == 'needs_review'


# ---- §2 Ambiguous exceptions ------------------------------------------------------------------------------------

def test_override_wording_is_not_a_precedence_rule():
    def critic(i):
        if i['category'] == 'unresolved_rule_precedence':
            return confirm(i, verdict='rejected', semantic_claim_valid=False, explanation='Частное правило важнее общего.',
                           conflict_analysis=dict(SELF_CONFIRMING, resolution={
                               'kind': 'exception', 'quote': 'даже если у пациента уже есть активная запись'}))
        return confirm(i)
    d, _ = run(CLINIC, handler(critic=critic))
    f = find(d, lambda f: f['category'] == 'unresolved_rule_precedence')
    assert f['tier'] == 'candidate' and f['review']['unresolved_precedence']


def test_explicit_exception_is_respected():
    texts = {'REQ-001': 'Не более одного напоминания в сутки. Ограничение не распространяется на напоминания о просрочке.',
             'REQ-002': 'Напоминание о просрочке отправляется сразу после её возникновения.'}
    issue = conflict_issue(['REQ-001', 'REQ-002'], ['Не более одного напоминания в сутки', 'отправляется сразу'])
    item = confirm({'issue_id': 'ISS-001', 'severity': 'major'}, verdict='rejected', semantic_claim_valid=False,
                   conflict_analysis={'shared_scope': True, 'compatible': True, 'resolution': {
                       'kind': 'exception', 'quote': 'Ограничение не распространяется на напоминания о просрочке'}})
    assert review.reconcile(item, issue, {'ISS-001'}, False, texts)['verdict'] == 'rejected'
    ok_, _ = review.resolution_check('exception', 'даже если уже отправлялось', issue, {'X': 'даже если уже отправлялось'})
    assert not ok_


# ---- §3 Second reviewer -----------------------------------------------------------------------------------------

def reject_precedence(i):
    if i['category'] == 'unresolved_rule_precedence':
        return confirm(i, verdict='rejected', semantic_claim_valid=False, explanation='Исключение очевидно.',
                       conflict_analysis={'shared_scope': True, 'compatible': True,
                                          'resolution': {'kind': 'exception', 'quote': 'не более одной активной записи'}})
    return confirm(i)


PRECEDENCE_DOC = """# Сервис заявок

## Требования

**Z-1.** Не допускается более одной заявки от клиента в сутки.

**Z-2.** Оператор обязан принять заявку в любом случае, если клиент сообщил о блокировке карты, даже при превышении числа заявок за сутки; это правило имеет преимущество перед ограничениями сервиса.
"""


def test_single_reviewer_cannot_remove_deterministic_conflict(tmp_path):
    doc = tmp_path / 'zayavki.md'
    doc.write_text(PRECEDENCE_DOC, encoding='utf8')

    def critic(i):
        if i['category'] == 'unresolved_rule_precedence':
            return confirm(i, verdict='rejected', semantic_claim_valid=False, explanation='Z-2 прямо задаёт приоритет.',
                           conflict_analysis={'shared_scope': True, 'compatible': True, 'resolution': {
                               'kind': 'precedence', 'quote': 'это правило имеет преимущество перед ограничениями сервиса'}})
        return confirm(i)
    d, _ = run(doc, handler(critic=critic))
    f = find(d, lambda f: f['category'] == 'unresolved_rule_precedence')
    assert f['tier'] == 'candidate'                       # not deleted by one model; the cited quote is kept for the customer
    assert any('вторая модель не настроена' in a for a in f['review']['adjustments'])

    def both(req):
        p = payload_of(req)
        if 'issues' in p:
            return ok([critic(i) for i in p['issues']])
        return handler()(req)
    d2, _ = run(doc, both, routes=(CLOUD, CLOUD2))
    f2 = find(d2, lambda f: f['category'] == 'unresolved_rule_precedence')
    assert f2['tier'] == 'rejected' and f2['review'].get('independent')   # two models, verified quote: rejection stands


def precedence_critic(i):
    if i['category'] == 'unresolved_rule_precedence':
        return confirm(i, verdict='rejected', semantic_claim_valid=False, explanation='Z-2 прямо задаёт приоритет.',
                       conflict_analysis={'shared_scope': True, 'compatible': True, 'resolution': {
                           'kind': 'precedence', 'quote': 'это правило имеет преимущество перед ограничениями сервиса'}})
    return confirm(i)


def test_unavailable_second_reviewer_keeps_conflict_and_models_are_reported_honestly(tmp_path):
    doc = tmp_path / 'zayavki.md'
    doc.write_text(PRECEDENCE_DOC, encoding='utf8')

    def h(req):
        p = payload_of(req)
        if 'issues' in p and req.url.host == 'cloud2.example':
            return httpx.Response(503, json={'error': 'overloaded'})
        if 'issues' in p:
            return ok([precedence_critic(i) for i in p['issues']])
        return handler()(req)
    d, _ = run(doc, h, routes=(CLOUD, CLOUD2))
    f = find(d, lambda f: f['category'] == 'unresolved_rule_precedence')
    assert f['tier'] == 'candidate' and f['review'].get('second_opinion') is None
    assert any('отклонение детерминированного конфликта одной моделью не принято' in a for a in f['review']['adjustments'])
    rm = d['passport']['review_models']
    assert 'cloud2:second-model' in rm['available'] and 'cloud2:second-model' not in rm['participated']
    assert 'cloud:cloud-model' in rm['participated']


# ---- §4 Same conflict with different IDs; different conflicts between the same requirements ------------------------

def lib_numeric_from_llm(p):
    return ok([{'ids': ['REQ-008', 'REQ-010'], 'category': 'contradiction', 'severity': 'major', 'kind': 'defect',
                'title': 'Максимальный срок выдачи в API меньше, чем в R-1',
                'description': 'R-1 разрешает выдачу до 30 дней, а API принимает только до 14 дней.',
                'question': 'Какой максимальный срок верный?',
                'evidence': [{'id': 'REQ-008', 'quote': '1–14 дней'},
                             {'id': 'REQ-010', 'quote': 'API возвращает 409'}]}])


def test_same_conflict_with_different_ids_has_one_primary():
    d, _ = run(LIB, handler(global_=lib_numeric_from_llm))
    numeric = [f for f in d['findings'] if f['tier'] in ('confirmed', 'candidate') and f['category'] == 'contradiction'
               and {'REQ-002', 'REQ-008'} <= set(f['requirement_ids'])]
    assert len(numeric) == 1 and numeric[0]['duplicates_merged']
    assert any('перепривязана (REQ-010 -> REQ-002)' in t for t in d['trace'])
    assert d['integrity'] == []


def test_different_conflicts_between_same_requirements_are_kept():
    num = conflict_issue(['REQ-001', 'REQ-002'], ['от 1 до 30 дней', '1–14 дней'], 'Срок', 'до 30 дней против до 14 дней')
    typ = conflict_issue(['REQ-001', 'REQ-002'], ['срок выдачи', 'integer'], 'Тип поля',
                         'В R-1 срок задаётся датой окончания, а в API — целым числом дней.')
    other_num = conflict_issue(['REQ-001', 'REQ-002'], ['не более 3 книг', 'не более 5 книг'], 'Лимит книг',
                               'до 3 книг против до 5 книг')
    assert not dedupe.same_conflict(num, typ)
    assert not dedupe.same_conflict(num, other_num)
    twin = conflict_issue(['REQ-002', 'REQ-009'], ['1–14 дней', 'до 30 дней'], 'Другой агент', '30 и 14 дней')
    assert dedupe.same_conflict(num, twin)


# ---- §5 Two true quotes, one of which does not prove the conflict ------------------------------------------------

def test_true_quote_without_competing_rule_blocks_confirmation():
    texts = {'REQ-015': 'Создаёт или обновляет порог расходов.', 'REQ-016': '| threshold | integer | Да | 1 000–500 000 KZT |'}
    issue = conflict_issue(['REQ-015', 'REQ-016'], ['Создаёт или обновляет порог расходов', '1 000–500 000 KZT'],
                           'Минимальный порог', 'Минимум 1 000 KZT против 5 000 KZT')
    assert 'REQ-015' in side_problems(issue, texts)
    assert review.evidence_gate(issue, texts)[0] == 'needs_review'
    item = confirm({'issue_id': 'ISS-001', 'severity': 'major'})
    assert review.reconcile(item, issue, {'ISS-001'}, False, texts)['verdict'] == 'needs_review'


# ---- §6 Finding IDs ---------------------------------------------------------------------------------------------

def test_finding_ids_unique_and_never_reused():
    d, _ = run(LIB, handler(global_=lib_numeric_from_llm))
    ids = [f['id'] for f in d['findings']]
    active = {f['id'] for f in d['findings'] if f['tier'] in ('confirmed', 'candidate')}
    merged = [x for f in d['findings'] for x in f['duplicates_merged']]
    assert len(ids) == len(set(ids))
    assert not set(merged) & active
    assert len(merged) == len(set(merged))
    assert d['integrity'] == [] and 'нарушений нет' in markdown(d)


def test_integrity_validator_detects_reused_id():
    d, _ = run(LIB, handler())
    from tz_agent.competition import integrity
    victim = next(f for f in d['findings'] if f['tier'] == 'confirmed')
    other = next(f for f in d['findings'] if f['tier'] == 'confirmed' and f['id'] != victim['id'])
    other['duplicates_merged'] = [victim['id']]
    assert any('одновременно активен' in p for p in integrity(d))


# ---- §7 Acceptance criteria with API section context --------------------------------------------------------------

def test_acceptance_uses_api_section_context():
    ctx = 'Требования к API / GET /cards/{cardId}/threshold\n\x00\nКлиент может просматривать порог по своим картам.'
    text = 'Возвращает текущий порог расходов и накопленную сумму. Метод не изменяет состояние системы.'
    good = {'given': 'для карты cardId установлен порог threshold', 'when': 'клиент выполняет GET-запрос к /cards/{cardId}/threshold',
            'then': 'возвращаются текущий порог и накопленная сумма, состояние не изменяется'}
    assert check_acceptance(good, text, ctx) == ''
    invented = dict(good, then='ответ кэшируется на 5 минут и не более 10 запросов в минуту')
    assert check_acceptance(invented, text, ctx)


def test_acceptance_draft_in_full_run_and_real_alternatives():
    def individual(p):
        ids = [r['id'] for r in p['requirements']]
        if p.get('mode') == 'findings_only':
            return ok({'findings': []})
        vs = verdicts(ids)
        for v in vs:
            if v['id'] == 'REQ-007':   # AC-01: «При записи на занятый интервал API возвращает 409.»
                v.update(testability='testable', acceptance={'given': 'выбранный интервал у врача уже занят',
                                                             'when': 'пациент записывается на этот интервал',
                                                             'then': 'API возвращает 409'})
        return ok({'verdicts': vs, 'findings': []})
    d, _ = run(CLINIC, handler(individual=individual))
    ac = next(r for r in d['requirements'] if r['id'] == 'REQ-007')
    assert ac['acceptance_draft'], ac['acceptance_reason']
    b01 = next(r for r in d['requirements'] if r['id'] == 'REQ-001')
    alts = b01['acceptance_alternatives']
    assert len(alts) == 2 and all({'given', 'when', 'then'} <= set(a) for a in alts)
    assert {a['then'] for a in alts} == {'значение принимается и сохраняется', 'значение отклоняется как недопустимое'}
    assert all(a['then'] not in b01['text'] for a in alts)    # not a copy of the requirement text


# ---- §8 Global answer: valid structure vs semantic completeness ------------------------------------------------------

def good_item(rid, quote):
    return {'ids': [rid], 'category': 'ambiguity', 'severity': 'minor', 'title': 'Неясность', 'description': 'Нужно уточнить.',
            'evidence': [{'id': rid, 'quote': quote}]}


def test_one_damaged_global_element_does_not_reject_the_batch():
    asked = []

    def g(p):
        asked.append(p)
        if 'repair' in p:
            return ok([])
        return ok([good_item('REQ-006', 'Интерфейс каталога должен быть удобным'),
                   good_item('REQ-007', 'Напоминания отправляются по e-mail'),
                   {'ids': ['REQ-999'], 'category': 'ambiguity', 'severity': 'minor', 'title': 'x', 'description': 'y'}])
    d, _ = run(LIB, handler(global_=g))
    grp = d['diagnostics']['global_groups'][0]
    assert d['coverage']['global_checked'] and grp['accepted'] == 2 and grp['rejected'] == 1
    assert len(asked) == 2 and len(asked[1]['repair']) == 1        # only the damaged element is re-asked


def test_mostly_damaged_global_answer_is_not_complete(monkeypatch):
    monkeypatch.setenv('LLM_GLOBAL_ATTEMPTS', '1')
    bad = {'ids': ['REQ-998'], 'category': 'ambiguity', 'severity': 'minor', 'title': 'x', 'description': 'y'}
    d, _ = run(LIB, handler(global_=lambda p: ok([bad, dict(bad, ids=['REQ-999']),
                                                   good_item('REQ-006', 'Интерфейс каталога должен быть удобным')])))
    assert d['coverage']['global_checked'] is False
    assert any('смысловая задача не выполнена' in t for t in d['trace'])


# ---- §9 Readiness and blocking counts ---------------------------------------------------------------------------------

def test_blocking_conflict_counted_once():
    d, _ = run(LIB, handler(global_=lib_numeric_from_llm))
    assert d['summary']['blocking'] == len(d['decision']['blocking'])
    blocking_pairs = [tuple(sorted(f['requirement_ids'])) for f in d['findings'] if f['blocking']]
    assert len(blocking_pairs) == len(set(blocking_pairs))
    assert d['integrity'] == []


def test_open_conflict_candidate_section_is_not_independent():
    def req(rid, sec):
        return {'id': rid, 'section': sec, 'status': 'complete', 'relations': {'selected': 1, 'checked': 1},
                'source': {'line': 1}, 'criteria': {}}
    reqs = [req('REQ-001', 'A'), req('REQ-002', 'B'), req('REQ-003', 'B'), req('REQ-004', 'C')]
    blocking = {'id': 'ISS-001', 'category': 'contradiction', 'tier': 'confirmed', 'severity': 'major', 'blocking': True,
                'requirement_ids': ['REQ-001'], 'status': 'подтверждено'}
    open_ = {'id': 'ISS-002', 'category': 'unresolved_rule_precedence', 'tier': 'candidate', 'severity': 'major',
             'blocking': False, 'requirement_ids': ['REQ-002', 'REQ-003'], 'status': 'на проверке'}
    cov = {'global_checked': True, 'individual_checked': 4, 'individual_total': 4}
    dec = decide(reqs, [blocking, open_], cov, {'requirements': 4, 'located': 4, 'empty_pages': []}, False)
    assert dec['code'] == 'NOT_READY'
    assert dec['agreement_sections'] == ['B'] and dec['independent_sections'] == ['C']
    assert any('ждут решения заказчика' in n for n in dec['notes'])


# ---- §10 Diagnostics ----------------------------------------------------------------------------------------------

def test_unknown_token_usage_is_not_called_timeout():
    state = {'n': 0}

    def h(req):
        p = payload_of(req)
        if 'pairs' in p and state['n'] == 0:
            state['n'] += 1
            return httpx.Response(503, json={})
        return handler()(req)
    d, _ = run(LIB, h)
    t = d['diagnostics']['llm']['total']
    assert t['unknown_by_status'] == {'HTTP 503': 1}
    md = markdown(d)
    assert 'HTTP 503: 1' in md and '(таймаут)' not in md


def test_invalid_json_diagnostics_show_reason(monkeypatch):
    monkeypatch.setenv('OLLAMA_NATIVE', '1')
    monkeypatch.setenv('OLLAMA_NUM_PREDICT', '256')

    def h(req):
        body = json.loads(req.content)
        user = json.loads(body['messages'][1]['content'])
        if 'registry' in user:
            return httpx.Response(200, json={'message': {'content': '{"items": [{"ids": ["REQ-0'}, 'done_reason': 'length',
                                             'prompt_eval_count': 100, 'eval_count': 256})
        if 'pairs' in user:
            res = [{'pair': x['pair'], 'conflict': False} for x in user['pairs']]
        elif 'requirements' in user:
            res = {'findings': []} if user.get('mode') == 'findings_only' else \
                {'verdicts': verdicts([r['id'] for r in user['requirements']]), 'findings': []}
        else:
            res = [confirm(i) for i in user['issues']]
        if isinstance(res, list):
            res = {'items': res}
        return httpx.Response(200, json={'message': {'content': json.dumps(res, ensure_ascii=False)}, 'done_reason': 'stop',
                                         'prompt_eval_count': 10, 'eval_count': 10})
    d, _ = run(LIB, h, routes=(LOCAL,))
    bad = [x for x in d['diagnostics']['llm']['total']['invalid_outputs'] if x['stage'] == 'global']
    assert bad and bad[0]['finish'] == 'length' and bad[0]['json_mode'] == 'schema' and bad[0]['num_predict'] == 256
    assert 'обрезан лимитом длины' in markdown(d)


# ---- Console look (cosmetic) ------------------------------------------------------------------------------------

def test_loading_cat_only_in_terminal(monkeypatch):
    import io
    import time
    from tz_agent.console_cat import LoadingCat

    class Tty(io.StringIO):
        def isatty(self):
            return True
    plain = io.StringIO()
    with LoadingCat(stream=plain):
        pass
    assert plain.getvalue() == ''                       # pipes, logs and tests stay clean
    tty = Tty()
    monkeypatch.delenv('DOCUKIT_NO_ANIM', raising=False)
    monkeypatch.delenv('NO_COLOR', raising=False)
    with LoadingCat('проверяю', stream=tty):
        time.sleep(0.4)
    out = tty.getvalue()
    assert '/^--^\\' in out and '(=^.^=)' in out and 'готово' in out and '\033[' in out
    monkeypatch.setenv('DOCUKIT_NO_ANIM', '1')
    off = Tty()
    with LoadingCat(stream=off):
        pass
    assert off.getvalue() == ''


# ---- Input files: supported formats, damaged and wrong files ------------------------------------------------------

@pytest.mark.parametrize('name, data, message', [
    ('empty.md', b'', 'Файл пустой'),
    ('spaces.txt', b'   \n\n  ', 'Файл пустой'),
    ('broken.pdf', b'%PDF-1.4\n garbage garbage', 'повреждён'),
    ('fake.pdf', b'\x89PNG\r\n\x1a\n' + bytes(300), 'не является PDF'),
    ('broken.docx', b'PK\x03\x04 not really a zip', 'повреждён или не является DOCX'),
    ('old_word.docx', b'\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1' + bytes(300), 'не является DOCX'),
    ('binary.txt', bytes(range(256)) * 20, 'не похож на текстовый документ'),
    ('old.doc', b'\xd0\xcf\x11\xe0' + bytes(100), 'не поддерживается'),
    ('picture.png', b'\x89PNG\r\n\x1a\n' + bytes(100), 'не поддерживается'),
    ('noext', b'text', 'не поддерживается'),
])
def test_bad_input_files_give_clear_errors_and_no_report(tmp_path, name, data, message, capsys):
    import agent
    doc = tmp_path / name
    doc.write_bytes(data)
    out = tmp_path / 'report.md'
    assert agent.main([str(doc), str(out), '--offline']) == 1
    err = capsys.readouterr().err
    assert message in err and 'Traceback' not in err
    assert not out.exists()


def test_supported_formats_and_encodings(tmp_path):
    import docx
    from tz_agent.parsing import read_file
    text = (LIB.read_text(encoding='utf-8'))
    (tmp_path / 'a.txt').write_bytes(text.encode('cp1251', errors='replace'))
    (tmp_path / 'b.txt').write_bytes(text.encode('utf-16'))          # «Юникод» из Блокнота
    (tmp_path / 'c.md').write_bytes(text.encode('utf-8-sig'))
    d = docx.Document()
    for line in text.splitlines():
        if line.strip():
            d.add_paragraph(line)
    d.save(tmp_path / 'd.docx')
    for name in ('a.txt', 'b.txt', 'c.md', 'd.docx'):
        assert 'R-1' in read_file(tmp_path / name), name


def test_scanned_and_locked_pdf(tmp_path):
    from reportlab.pdfgen import canvas
    from pypdf import PdfReader, PdfWriter
    from tz_agent.competition import Source
    scan = tmp_path / 'scan.pdf'
    c = canvas.Canvas(str(scan))
    c.rect(50, 50, 300, 300)
    c.save()
    with pytest.raises(ValueError, match='текстового слоя'):
        Source.load(scan)
    w = PdfWriter()
    w.append(PdfReader(str(scan)))
    w.encrypt('secret')
    locked = tmp_path / 'locked.pdf'
    with open(locked, 'wb') as fh:
        w.write(fh)
    with pytest.raises(ValueError, match='защищён паролем'):
        Source.load(locked)
