import json, time
from pathlib import Path
from fastapi.testclient import TestClient
from server import app
from tz_agent.competition import audit,markdown
from tz_agent import TZOrchestrator
from tz_agent.contest_core import extract

DEMO='''# Сервис переводов
## Функциональные требования
- Система должна отправлять уведомления.
- Время отклика системы не должно превышать 2 секунд.
- Время ответа API должно быть не более 500 мс.
## Интеграции
Интеграция с АБС банка и ПЦ через API. Формат обмена — JSON.
## Сроки
Разработка MVP — 2 месяца.
'''

def test_report_regression(tmp_path):
    p=tmp_path/'regression.md';p.write_text(DEMO,encoding='utf8');d=audit(p,local_only=True)
    assert not any(f['category']=='contradiction' for f in d['findings'])
    assert any('сценарий уведомления' in f['title'] for f in d['findings'])
    assert any('АБС банка' in r['text'] for r in d['requirements'])
    assert any('JSON' in r['text'] for r in d['requirements'])
    assert any('2 месяца' in r['text'] for r in d['requirements'])
    assert all(r['source'] for r in d['requirements'])
    assert not any(r['acceptance_draft'] for r in d['requirements'])

def test_different_subject_and_conflicting_intervals(tmp_path):
    p=tmp_path/'r.md';p.write_text('# Требования\n- Время отклика не более 500 мс.\n- Время отклика не менее 2 сек.\n- Время ответа API не более 200 мс.',encoding='utf8');d=audit(p,local_only=True)
    conflicts=[f for f in d['findings'] if f['category']=='contradiction']; assert len(conflicts)==1
    assert set(conflicts[0]['requirement_ids'])=={'REQ-001','REQ-002'}

def test_legacy_duplicate_and_context():
    s=TZOrchestrator().analyze(DEMO)
    assert sum(i.category in ('missing_section:acceptance','domain:acceptance') for i in s.issues)==1
    assert not any(i.category=='contradiction' for i in s.issues)
    f=next(i for i in s.issues if i.category=='domain:integrations');assert 'АБС' in f.evidence and 'уже перечисленных' in f.suggestion

def test_browser_contest_real_source_and_no_silent_offline(tmp_path):
    c=TestClient(app); assert 'Конкурсный аудит' in c.get('/').text; assert c.get('/studio').status_code==200
    files={'file':('regression.md',DEMO.encode())}
    assert c.post('/api/contest',files=files).status_code==422
    r=c.post('/api/contest',files=files,data={'offline':'true'});assert r.status_code==202,r.text
    jid=r.json()['id']
    for _ in range(100):
        j=c.get('/api/contest/'+jid).json()
        if j['status'] not in ('queued','running'):break
        time.sleep(.05)
    assert j['status']=='done',j
    assert j['summary']['partial'] and j['passport']['document']=='regression.md'
    result=c.get('/api/contest/'+jid+'/json');assert 'diagnostic' in result.headers['content-disposition'];d=result.json()
    p=tmp_path/'regression.md';p.write_text(DEMO,encoding='utf8');local=audit(p,local_only=True)
    assert d['requirements']==local['requirements'] and d['findings']==local['findings']
    assert 'Паспорт прогона' in c.get('/api/contest/'+jid+'/md').text
    assert 'Исходный документ' in c.get('/api/contest/'+jid+'/html').text

def test_notification_context_not_false_alarm(tmp_path):
    p=tmp_path/'r.md';p.write_text('# Требования\n- Система должна отправлять уведомления.\n- При успешном платеже клиент получает уведомление по SMS.',encoding='utf8');d=audit(p,local_only=True)
    assert not any('сценарий уведомления' in f['title'] for f in d['findings'])
