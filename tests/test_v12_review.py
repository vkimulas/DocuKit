"""v0.12: generic contest rules, report layout required by the task, partial-run behaviour."""
from types import SimpleNamespace

import agent
from tz_agent.competition import audit, markdown, decide, plural
from test_contest_v07 import DOC, mock_orch

API = '''# Спецификация
## Часть A
### Функциональные требования
* **Ф-1.** Хранить сумму операции в тиынах и порог в тенге.
### Требования к тестированию
заполняются тестировщиками
## Часть B
### Общие параметры
| Поле | Значение |
|---|---|
| **Request URL** | Dev: `/x` . Prod: — |
### Query-параметры
| Parameter | Format | Mandatory | Description | DB field |
|---|---|---|---|---|
| `amount` | integer | Да | Сумма | — |
### Ответ
Если результат 200 или 201 — успешный.

| Parameter | Format | Logic | Description | DB field |
|---|---|---|---|---|
| `amount` | string | При успехе | Сумма | — |
### Статусы
**200.** Ответ в случае успешного выполнения метода.
**403.** Ответ в случае, если доступ запрещён.
#### 403. Unsuccessful — Forbidden
Для чужой карты возвращается 404.
'''


def _findings(tmp_path, text):
    p = tmp_path / 'req.md'
    p.write_text(text, encoding='utf8')
    return audit(p, local_only=True)


def test_generic_rules_find_seeded_defects(tmp_path):
    d = _findings(tmp_path, API)
    titles = [f['title'] for f in d['findings']]
    assert 'Раздел не заполнен' in titles
    assert 'Параметр «amount» имеет разные типы' in titles
    assert 'Денежные величины в разных единицах' in titles
    assert any(t.startswith('Статус 403 описан, но фактически возвращается 404') for t in titles)
    assert 'Статус 201 упомянут, но не описан' in titles
    assert any(t.startswith('Не заполнено значение «Request URL»') for t in titles)
    # A dash in a wide parameter table means "no DB field", not a gap.
    assert not any('«amount»' in t and 'Не заполнено' in t for t in titles)


def test_no_false_status_from_money_amounts(tmp_path):
    d = _findings(tmp_path, '# T\n## Функциональные требования\n- Ответ: расходы 48 500 ₸, порог 1 000 000 ₸.\n')
    assert not any(f['title'].startswith('Статус') for f in d['findings'])


def test_report_follows_task_sections(tmp_path):
    d = _findings(tmp_path, API)
    md = markdown(d)
    order = ['## 1. Паспорт прогона', '## 2. Как агент нарезал требования', '## 3. Проверка каждого требования',
             '## 4. Проверка всего набора требований', '## 5. Сводка', '## 6. Итог']
    positions = [md.index(h) for h in order]
    assert positions == sorted(positions)
    from tz_agent.competition import VERSION
    assert f'| Версия агента | {VERSION} (' in md
    assert 'Ранжирование по важности' in md and 'Дефекты по типам' in md and '### Критичные дефекты' in md
    assert 'Прогон без LLM' in md
    assert 'сценарий не сформирован' not in md  # no boilerplate rows


def test_decision_is_explicit():
    req = [{'id': 'REQ-001', 'section': 'S', 'status': 'complete'}]
    cov = {'global_checked': True}
    summ = {'located': 1, 'empty_pages': []}
    base = {'requirement_ids': ['REQ-001'], 'id': 'ISS-001', 'severity': 'major'}
    confirmed = dict(base, tier='confirmed', category='contradiction', blocking=True)
    assert decide(req, [confirmed], cov, summ, False)['code'] == 'NOT_READY'
    major = dict(base, tier='confirmed', category='ambiguity', blocking=False)
    assert decide(req, [major], cov, summ, False)['code'] == 'CONDITIONAL'
    assert decide(req, [], cov, summ, False)['code'] == 'NO_BLOCKERS_FOUND'
    assert decide(req, [], cov, summ, True)['code'] == 'INCONCLUSIVE'
    assert plural(1, 'противоречие', 'противоречия', 'противоречий') == '1 противоречие'
    assert plural(5, 'противоречие', 'противоречия', 'противоречий') == '5 противоречий'


def test_partial_llm_run_still_writes_report(tmp_path, monkeypatch):
    p = tmp_path / 'req.md'
    p.write_text(DOC, encoding='utf8')
    o = mock_orch(True)
    real = agent.audit
    monkeypatch.setattr(agent, 'audit', lambda path, **kw: real(path, orch=o))
    out = tmp_path / 'report.md'
    try:
        assert agent.main([str(p), str(out)]) == 2
        assert out.exists() and 'Частичный прогон' in out.read_text(encoding='utf8')
        out.unlink()
        assert agent.main([str(p), str(out), '--strict']) == 1 and not out.exists()
    finally:
        o.llm.close()


def test_gemini_key_used_without_router(monkeypatch):
    from tz_agent import llm as mod
    monkeypatch.setattr(mod, 'settings', SimpleNamespace(base_url=None, model='gpt-4o-mini', api_key=''))
    for k, v in {'FORCE_OFFLINE': '0', 'LLM_ROUTER': '0', 'LLM_ALLOW_CLOUD': '1',
                 'GEMINI_API_KEY': 'fake', 'GEMINI_MODEL': 'gemini-test'}.items():
        monkeypatch.setenv(k, v)
    routes = mod.providers()
    assert routes and routes[0].name == 'gemini' and routes[0].model == 'gemini-test'
    assert 'generativelanguage.googleapis.com' in routes[0].url
