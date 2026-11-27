import json
import httpx
import pytest
from threading import Event
from types import SimpleNamespace
from tz_agent.llm import LLM, LLMError, Provider, parse_json
from tz_agent.competition import audit
from tz_agent.contest_core import CRITERIA,extract

ROUTE=Provider('mock','http://localhost/v1','mock')

def response(result):
    return httpx.Response(200,json={'choices':[{'message':{'content':json.dumps(result)}}],'usage':{'total_tokens':10}})

def test_retry_after_timeout(monkeypatch):
    seen=[]; updates=[]
    def handle(req):
        seen.append(req)
        if len(seen)==1:raise httpx.ReadTimeout('mock timeout',request=req)
        return response({'ok':True})
    llm=LLM(routes=[ROUTE],transport=httpx.MockTransport(handle),progress=updates.append)
    monkeypatch.setattr(llm,'_wait',lambda _:None)
    try:
        assert llm.chat_json('s','u')=={'ok':True}
        assert [e['status'] for e in llm.events]==['ReadTimeout','ok']
        assert llm.calls==2 and llm.tokens==10 and any(p.get('status')=='retry' for p in updates)
    finally:llm.close()

def test_native_gemini(monkeypatch):
    monkeypatch.setenv('GEMINI_NATIVE','1')
    def handle(req):
        assert req.url.path=='/v1beta/models/gemini-test:generateContent'
        assert req.headers['x-goog-api-key']=='test-secret' and 'Authorization' not in req.headers
        body=json.loads(req.content);assert body['generationConfig']['responseMimeType']=='application/json'
        return httpx.Response(200,json={'candidates':[{'content':{'parts':[{'text':'thinking','thought':True},{'text':'{"ok":true}'}]},'finishReason':'STOP'}],'usageMetadata':{'totalTokenCount':12}})
    llm=LLM(routes=[Provider('gemini','https://generativelanguage.googleapis.com/v1beta/openai/','gemini-test','test-secret')],transport=httpx.MockTransport(handle))
    try:assert llm.chat_json('s','u')=={'ok':True} and llm.tokens==12 and 'test-secret' not in str(llm.events)
    finally:llm.close()

def test_truncated_json_not_nested_success():
    with pytest.raises(LLMError):parse_json('{"verdicts":[{"id":"REQ-001"}')
    with pytest.raises(LLMError):parse_json('[{"id":"REQ-001"},')

def doc(tmp_path):
    p=tmp_path/'doc.md';p.write_text('# Требования\nВерсия: 1.0.\n'+'\n'.join(f'**F-{i:02}.** Система должна хранить запись {i}.' for i in range(1,13)),encoding='utf8');return p

def model_result(req, partial_first=False, seen=None):
    payload=json.loads(json.loads(req.content)['messages'][1]['content'])
    if 'registry' in payload:return []
    if 'pairs' in payload:return [{'pair':x['pair'],'conflict':False} for x in payload['pairs']]
    if 'requirements' in payload:
        ids=[r['id'] for r in payload['requirements']]
        if seen is not None:seen.append(ids)
        if partial_first and len(ids)>2:ids=ids[:2]
        return {'verdicts':[{'id':i,'testability':'needs_clarification','reason':'Уточнить срок хранения.','criteria':{k:'unknown' for k in CRITERIA},'acceptance':None} for i in ids],'findings':[]}
    if 'pairs' in payload:return [{'pair':x['pair'],'conflict':False} for x in payload['pairs']]
    return critic_answer(payload)

def critic_answer(payload):
    """v0.13 structured reviewer answer."""
    return [{'issue_id':i['issue_id'],'verdict':'confirmed','evidence_valid':True,'semantic_claim_valid':True,'context_checked':True,'contradicting_requirement_ids':[],'duplicate_of':'','severity_recommendation':i['severity'],'explanation':'Проверка.','required_clarification':''} for i in payload['issues']]

def test_recover_missing_verdicts(tmp_path,monkeypatch):
    monkeypatch.setenv('LLM_BATCH_SIZE','6');monkeypatch.setenv('LLM_BATCH_SIZE_LOCAL','6');monkeypatch.setenv('LLM_CACHE','0');seen=[]
    llm=LLM(routes=[ROUTE],transport=httpx.MockTransport(lambda r:response(model_result(r,True,seen))))
    try:d=audit(doc(tmp_path),orch=SimpleNamespace(llm=llm))
    finally:llm.close()
    assert d['coverage']['individual_checked']==12 and d['coverage']['global_checked'] and not d['summary']['partial']
    assert seen[0]==['REQ-001','REQ-002','REQ-003','REQ-004','REQ-005','REQ-006']
    assert all('REQ-001' not in group and 'REQ-002' not in group for group in seen[1:])

def test_validated_checkpoint_reuse(tmp_path,monkeypatch):
    monkeypatch.setenv('LLM_CACHE','1');monkeypatch.setenv('LLM_CACHE_DIR',str(tmp_path/'cache'));monkeypatch.setenv('LLM_BATCH_SIZE','6')
    p=doc(tmp_path)
    first=LLM(routes=[ROUTE],transport=httpx.MockTransport(lambda r:response(model_result(r))))
    try:d=audit(p,orch=SimpleNamespace(llm=first));assert not d['summary']['partial']
    finally:first.close()
    def no_network(req):raise AssertionError('Completed stage must reuse checkpoint')
    second=LLM(routes=[ROUTE],transport=httpx.MockTransport(no_network))
    try:d=audit(p,orch=SimpleNamespace(llm=second));assert not d['summary']['partial'] and d['passport']['llm_attempts']==0 and d['passport']['cache_hits']>=3
    finally:second.close()

def test_cancel_prevents_new_calls():
    cancel=Event();cancel.set()
    llm=LLM(routes=[ROUTE],transport=httpx.MockTransport(lambda r:pytest.fail('cancelled')),cancel=cancel)
    try:
        with pytest.raises(LLMError):llm.chat_json('s','u')
        assert llm.calls==0
    finally:llm.close()

def test_metadata_and_http_methods_not_requirements(tmp_path):
    p=tmp_path/'api.md';p.write_text('# Требования\nВерсия: 1.0.\n## GET /resource\nЧитает запись.\n## PUT /resource\nОбновляет запись.',encoding='utf8')
    llm=LLM(routes=[])
    try:d=audit(p,orch=SimpleNamespace(llm=llm))
    finally:llm.close()
    assert not any('Версия:' in r['text'] for r in d['requirements'])
    assert not any(f['category']=='terminology' for f in d['findings'])
