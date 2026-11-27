import json
from types import SimpleNamespace
import httpx
from tz_agent.llm import LLM, Provider
from tz_agent.competition import audit, markdown
from tz_agent.contest_core import CRITERIA
from test_v09_recovery import response, doc, model_result, ROUTE, critic_answer


def test_preserve_valid_verdict_on_invalid_findings(tmp_path, monkeypatch):
    monkeypatch.setenv('LLM_CACHE','0')
    monkeypatch.setenv('LLM_MAX_CALLS','20')
    def handle(req):
        result=model_result(req)
        if isinstance(result,dict):result['findings']=[{'invalid':True}]
        return response(result)
    llm=LLM(routes=[ROUTE],transport=httpx.MockTransport(handle))
    try:d=audit(doc(tmp_path),orch=SimpleNamespace(llm=llm))
    finally:llm.close()
    assert d['summary']['partial'] and d['coverage']['individual_checked']==0
    assert d['coverage']['assessment_saved']==12
    assert all(len(r['criteria'])==10 for r in d['requirements'])
    assert 'неполный список замечаний' in markdown(d)


def test_budget_leaves_critic_and_detailed_errors(tmp_path,monkeypatch):
    monkeypatch.setenv('LLM_MAX_CALLS','8');monkeypatch.setenv('LLM_BATCH_SIZE','3');monkeypatch.setenv('LLM_RETRIES','0');monkeypatch.setenv('LLM_CACHE','0')
    stages=[]
    def handle(req):
        payload=json.loads(json.loads(req.content)['messages'][1]['content'])
        if 'registry' in payload:
            stages.append('global');return response([])
        if 'requirements' in payload:
            stages.append('individual');return httpx.Response(200,json={'choices':[{'message':{'content':'broken'}}]})
        stages.append('critic');return response(model_result(req))
    p=tmp_path/'d.md';p.write_text('# Требования\n- Система должна быстро обрабатывать данные.\n'+'\n'.join(f'- Система должна хранить запись {i}.' for i in range(12)),encoding='utf8')
    llm=LLM(routes=[ROUTE],transport=httpx.MockTransport(handle))
    try:d=audit(p,orch=SimpleNamespace(llm=llm))
    finally:llm.close()
    assert 'critic' in stages and d['coverage']['critic_checked']>=1
    assert len(stages)<=8 and d['summary']['partial'] and 'InvalidJSON' in markdown(d)


def test_structured_native_fallback(tmp_path,monkeypatch):
    monkeypatch.setenv('GEMINI_NATIVE','1');monkeypatch.setenv('GEMINI_STRUCTURED','1');monkeypatch.setenv('LLM_RETRIES','0');monkeypatch.setenv('LLM_MIN_INTERVAL','0');monkeypatch.setenv('LLM_CACHE','0');monkeypatch.setenv('LLM_MAX_CALLS','40')
    schemas=[]
    def handle(req):
        body=json.loads(req.content);schema=body['generationConfig'].get('responseJsonSchema');schemas.append(schema)
        if len(schemas)==1:
            assert schema['type']=='array';return httpx.Response(400,json={'error':{'message':'simulated'}})
        assert schema is None
        payload=json.loads(body['contents'][0]['parts'][0]['text'])
        if 'registry' in payload:result=[]
        elif 'pairs' in payload:result=[{'pair':x['pair'],'conflict':False} for x in payload['pairs']]
        elif 'requirements' in payload:result={'verdicts':[{'id':r['id'],'testability':'needs_clarification','reason':'Уточнение','criteria':{k:'unknown' for k in CRITERIA}} for r in payload['requirements']],'findings':[]}
        else:result=critic_answer(payload)
        return httpx.Response(200,json={'candidates':[{'content':{'parts':[{'text':json.dumps(result)}]},'finishReason':'STOP'}]})
    llm=LLM(routes=[Provider('gemini','https://generativelanguage.googleapis.com/v1beta/openai/','gemini-test','dummy')],transport=httpx.MockTransport(handle))
    try:d=audit(doc(tmp_path),orch=SimpleNamespace(llm=llm))
    finally:llm.close()
    assert not d['summary']['partial'] and d['coverage']['individual_checked']==12
    assert d['passport']['llm_events'][0]['status']=='HTTP 400'
    assert 'dummy' not in markdown(d)


def test_partial_valid_batch_cached(tmp_path,monkeypatch):
    monkeypatch.setenv('LLM_CACHE','1');monkeypatch.setenv('LLM_CACHE_DIR',str(tmp_path/'cache'));monkeypatch.setenv('LLM_BATCH_SIZE','6');monkeypatch.setenv('LLM_MAX_CALLS','40')
    p=doc(tmp_path)
    first=LLM(routes=[ROUTE],transport=httpx.MockTransport(lambda r:response(model_result(r,True))))
    try:d=audit(p,orch=SimpleNamespace(llm=first));assert not d['summary']['partial']
    finally:first.close()
    def forbidden(req):raise AssertionError('all checkpoints should be reused')
    second=LLM(routes=[ROUTE],transport=httpx.MockTransport(forbidden))
    try:d=audit(p,orch=SimpleNamespace(llm=second));assert not d['summary']['partial'] and second.calls==0
    finally:second.close()


def test_duplicate_vague_speed_across_categories(tmp_path,monkeypatch):
    monkeypatch.setenv('LLM_CACHE','0')
    p=tmp_path/'doc.md';p.write_text('# Требования\n- Система должна быстро выполнять поиск.',encoding='utf8')
    def handle(req):
        payload=json.loads(json.loads(req.content)['messages'][1]['content'])
        if 'registry' in payload:return response([{'ids':['REQ-001'],'category':'not_verifiable','severity':'major','title':'Не указана метрика скорости','description':'Слово быстро не задаёт время ответа','question':'Какое время ответа?'}])
        return response(model_result(req))
    llm=LLM(routes=[ROUTE],transport=httpx.MockTransport(handle))
    try:d=audit(p,orch=SimpleNamespace(llm=llm))
    finally:llm.close()
    assert d['summary']['active_findings']==1
    assert len(d['findings'][0]['questions'])>=1
