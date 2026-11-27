import os
os.environ['FORCE_OFFLINE']='1'
from tz_agent import TZOrchestrator
from tz_agent.parsing import split_sections, extract_requirements


def test_magic_markers_do_not_hide_defects():
    s=TZOrchestrator().analyze('# Требования\n- Система должна быстро работать (уточнено: да).\n- Время отклика 2 сек.\n- Время отклика 500 мс.\n- Противоречие (время отклика) снято: да.')
    assert any(i.category=='contradiction' for i in s.issues)
    assert any(i.category=='ambiguity' for i in s.issues)
    assert all(q in s.raw_text for i in s.issues for q in i.evidence_quotes)
    assert any(t.status=='blocked' for t in s.tests)


def test_real_edit_improves_quality():
    o=TZOrchestrator()
    a=o.analyze('# Функциональные требования\n- Система должна быстро выполнять перевод.')
    b=o.analyze('# Функциональные требования\n- Система должна выполнять перевод за 2 секунды.')
    assert next(x.score for x in b.scores if x.name=='Ясность требований') > next(x.score for x in a.scores if x.name=='Ясность требований')


def test_numbered_requirements_and_tables():
    r=extract_requirements(split_sections('# Функции\n1. Система должна отправлять уведомления.\n| REQ-5 | Система должна сохранять отчёты |'))
    assert len(r)==2


def test_malformed_model_falls_back():
    class Bad:
        enabled=True
        def chat_json(self,*a): return [{'severity':'nonsense','req_id':'REQ-001','title':'x'}]
    s=TZOrchestrator(Bad()).analyze('# Функции\n- Система должна быстро выполнять перевод.')
    assert 'частичный' in s.mode
    assert any(i.category=='ambiguity' for i in s.issues)
    assert s.tests
    assert all(set(q.issue_ids)<={i.id for i in s.issues} for q in s.questions)


def test_payment_check_and_negation():
    s=TZOrchestrator().analyze('# Функции\n- Система должна выполнять платежи.\n- Шифрование не предусмотрено.')
    assert {'domain:idempotency','domain:encryption'}<={i.category for i in s.issues}


def test_empty_input():
    import pytest
    with pytest.raises(ValueError): TZOrchestrator().analyze(' ')
