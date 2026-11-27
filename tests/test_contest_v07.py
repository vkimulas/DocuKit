import json
from types import SimpleNamespace
from tz_agent.competition import audit, markdown
from tz_agent.contest_core import extract, CRITERIA
from tz_agent.llm import LLM, Provider
from agent import main
import httpx

DOC='''# Example
## Part A
### Функциональные требования
* **Ф-1.** Клиент сохраняет настройку.
* **Ф-2.** Сервис читает настройку.
### Sequence Diagram
Клиент → сервис.
### Ревью требований
| Проверка | Статус |
|---|---|
| Проверка готовности | Да / Нет |
## Part B
### Общие параметры
| Поле | Значение |
|---|---|
| **REST type** | GET |
| **Author** | Test |
### Логика работы метода
1. Заменить настройку.
### Ответ
**200.** Ответ в случае успешного выполнения метода.
#### 200. Successful
```json
{"result":"ERROR"}
```
'''

def test_hierarchy_tables_bold_ids(tmp_path):
    p=tmp_path/'req.md';p.write_text(DOC,encoding='utf8');d=audit(p,local_only=True)
    assert d['summary']['located']==d['summary']['requirements']
    assert {'Ф-1','Ф-2'}<={r['source']['original_id'] for r in d['requirements']}
    assert not any('Да / Нет' in r['text'] or 'Author' in r['text'] or '| Поле |' in r['text'] for r in d['requirements'])
    assert any('Sequence Diagram' in r['section'] for r in d['requirements'])
    assert any(f['category']=='interface_semantics' and len(f['evidence'])==2 for f in d['findings'])
    assert any(f['title'].startswith('Неоднозначность HTTP') for f in d['findings'])
    assert d['summary']['partial']

def mock_orch(incomplete=False):
    """v0.13 protocol mock: findings carry verbatim quotes; reviewer answers with structured fields."""
    def respond(req):
        body=json.loads(req.content); payload=json.loads(body['messages'][1]['content']); sys=body['messages'][0]['content']
        if 'verdicts' in sys:
            vs=[{'id':r['id'],'testability':'testable','reason':'Тестовая оценка схемы.','criteria':{k:'unknown' for k in CRITERIA},'acceptance':{'given':'Настройка существует','when':'Клиент читает настройку','then':'Сервис возвращает настройку'}} for r in payload['requirements']]
            result={'verdicts':vs[:-1] if incomplete else vs,'findings':[]}
        elif payload.get('mode')=='findings_only':
            result={'findings':[]}
        elif 'registry' in payload:
            a,b=payload['registry'][:2];result=[{'ids':[a['id'],b['id']],'category':'contradiction','severity':'critical','kind':'defect','title':'Тестовый кандидат','description':'Искусственная проверка схемы, не реальный вывод.','question':'Какое правило действует?','evidence':[{'id':a['id'],'quote':a['text'][:20],'explains':'сторона A'},{'id':b['id'],'quote':b['text'][:20],'explains':'сторона B'}]}]
        elif 'pairs' in payload:
            result=[{'pair':p['pair'],'conflict':False} for p in payload['pairs']]
        else:
            result=[{'issue_id':i['issue_id'],'verdict':'confirmed','evidence_valid':True,'semantic_claim_valid':True,'context_checked':True,'contradicting_requirement_ids':[],'duplicate_of':'','severity_recommendation':i['severity'],'explanation':'Цитаты доказывают дефект.','required_clarification':''} for i in payload['issues']]
        return httpx.Response(200,json={'choices':[{'message':{'content':json.dumps(result)}}]})
    return SimpleNamespace(llm=LLM(routes=[Provider('mock','http://localhost/v1','mock-test')],transport=httpx.MockTransport(respond)))

def test_full_mock_model_protocol(tmp_path):
    p=tmp_path/'requirements.md';p.write_text(DOC,encoding='utf8');o=mock_orch()
    try:d=audit(p,orch=o)
    finally:o.llm.close()
    assert not d['summary']['partial']
    assert d['coverage']['global_checked'] and d['coverage']['individual_checked']==d['summary']['requirements']
    assert any(f['blocking'] for f in d['findings'])
    assert 'Обоснование' in markdown(d)

def test_incomplete_mock_not_full(tmp_path):
    p=tmp_path/'requirements.md';p.write_text(DOC,encoding='utf8');o=mock_orch(True)
    try:d=audit(p,orch=o)
    finally:o.llm.close()
    assert d['summary']['partial'] and d['coverage']['individual_checked']<d['summary']['requirements']

def test_cli_default_fails_without_llm(tmp_path):
    p=tmp_path/'req.md';p.write_text(DOC,encoding='utf8');out=tmp_path/'report.md'
    assert main([str(p),str(out)])==1 and not out.exists()
