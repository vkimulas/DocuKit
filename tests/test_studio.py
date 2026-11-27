import time
from fastapi.testclient import TestClient
from server import app
from tz_agent import TZOrchestrator
from tz_agent.insights import insights,comparison

client=TestClient(app)
def wait(jid):
    for _ in range(100):
        r=client.get('/api/jobs/'+jid); assert r.status_code==200
        job=r.json()
        if job['status']=='done':return job
        assert job['status']!='error',job
        time.sleep(.05)
    raise AssertionError('timeout')
def test_api_workflow():
    assert client.get('/').status_code==200
    sample=client.get('/api/config').json()['sample']
    r=client.post('/api/analyze',json={'text':sample}); assert r.status_code==202
    j=wait(r.json()['id']);s=j['result']['state'];i=j['result']['insights']
    assert j['stages']['tester']=='done' and len(i['matrix'])==len(s['requirements'])
    for a in i['sources'].values():
        for q in a:
            for p in q['occurrences']:assert sample[p['start']:p['end']]==q['quote']
    assert client.get('/api/jobs/'+j['id']+'/report').status_code==200
    assert client.get('/api/jobs/'+j['id']+'/json').status_code==200
    q=s['questions'][0]['id'];r=client.post('/api/jobs/'+j['id']+'/propose',json={'answers':{q:'Нужно согласовать'}});assert r.status_code==202
    p=wait(r.json()['id']);assert p['result']['text']==sample
    r=client.post('/api/analyze',json={'text':sample,'parent':j['id']});j2=wait(r.json()['id']);assert j2['result']['comparison']['delta']==0

def test_api_validation():
    assert client.post('/api/analyze',json={'text':' '}).status_code==422
    assert client.post('/api/parse',files={'file':('test.exe',b'abc')}).status_code==415
    assert client.post('/api/parse',files={'file':('test.txt',b'hello')}).json()['text']=='hello'
    assert client.post('/api/analyze',json={'text':'hello'},headers={'origin':'https://evil.example'}).status_code==403
    assert client.get('/',headers={'host':'evil.example'}).status_code==403

def test_topic_specific_encryption():
    s=TZOrchestrator().analyze('# Требования\n- Система должна использовать TLS 1.3 для передачи данных.')
    assert any(i.category=='domain:encryption' for i in s.issues)
    t=TZOrchestrator().analyze('# Требования\n- Система должна использовать TLS 1.3 для передачи данных и AES-256 при хранении.')
    assert not any(i.category=='domain:encryption' for i in t.issues)

def test_version_comparison():
    o=TZOrchestrator();a=o.analyze('# Функции\n- Система должна быстро выполнять перевод.');b=o.analyze('# Функции\n- Система должна выполнять перевод за 2 секунды.')
    assert comparison(a,b)['not_repeated']>0
    assert insights(a)['requirements_with_tests']==1

def test_compatible_upper_bounds():
    s=TZOrchestrator().analyze('# Функции\n- Время отклика не более 2 сек.\n- Время отклика не более 500 мс.')
    assert not any(i.category=='contradiction' for i in s.issues)

def test_permission_conflict():
    s=TZOrchestrator().analyze('# Функции\n- Оператор может удалять историю операций.\n- Оператор не может удалять историю операций.')
    assert any(i.title=='Возможный конфликт разрешения и запрета' for i in s.issues)
