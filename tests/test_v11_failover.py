import json
from types import SimpleNamespace
import httpx
from tz_agent.llm import LLM, Provider, providers
from tz_agent.response_schema import contract
from tz_agent.competition import audit, markdown
from tz_agent.contest_core import CRITERIA
from test_v09_recovery import response, critic_answer


def test_503_cools_primary_and_uses_backup(monkeypatch):
    monkeypatch.setenv('LLM_OUTAGE_COOLDOWN','30')
    monkeypatch.setenv('LLM_MIN_INTERVAL','0')
    monkeypatch.setenv('LLM_RETRIES','0')
    seen=[]
    def handle(req):
        seen.append(req.url.host)
        if req.url.host=='primary.example':return httpx.Response(503)
        return response({'ok':True})
    routes=[Provider('primary','https://primary.example/v1','a','fake'),Provider('backup','https://backup.example/v1','b','fake')]
    llm=LLM(routes=routes,transport=httpx.MockTransport(handle))
    try:
        assert llm.chat_json('s','u')=={'ok':True}
        assert llm.chat_json('s','another')=={'ok':True}
        assert seen==['primary.example','backup.example','backup.example']
        assert [e['status'] for e in llm.events]==['HTTP 503','ok','ok']
    finally:llm.close()


def test_fallback_requires_explicit_cloud_permission(monkeypatch):
    from tz_agent import llm as mod
    monkeypatch.setattr(mod,'settings',SimpleNamespace(base_url='https://primary.example/v1',model='a',api_key='fake'))
    for k,v in {'FORCE_OFFLINE':'0','LLM_ROUTER':'0','LLM_ALLOW_CLOUD':'1','LLM_FALLBACK_BASE_URL':'https://backup.example/v1','LLM_FALLBACK_MODEL':'b','LLM_FALLBACK_API_KEY':'fake'}.items():monkeypatch.setenv(k,v)
    assert [p.name for p in providers()]==['configured','fallback']
    assert providers(local_only=True)==[]
    monkeypatch.setenv('LLM_ALLOW_CLOUD','0')
    assert providers()==[]


def test_schema_finding_ids_are_scoped():
    schema=contract('individual',json.dumps({'requirements':[{'id':'REQ-001'}]}))
    ids=schema['properties']['findings']['items']['properties']['ids']['items']['enum']
    assert ids==['REQ-001']
    schema=contract('global',json.dumps({'registry':[{'id':'REQ-001'},{'id':'REQ-002'}]}))
    assert schema['items']['properties']['ids']['items']['enum']==['REQ-001','REQ-002']


def test_swapped_reason_rejected_and_recovered(tmp_path,monkeypatch):
    monkeypatch.setenv('LLM_CACHE','0');monkeypatch.setenv('LLM_BATCH_SIZE','2');monkeypatch.setenv('LLM_MIN_INTERVAL','0')
    p=tmp_path/'doc.md';p.write_text('# Требования\n- Система должна обрабатывать запрос быстро.\n- Система должна обрабатывать события и т. д.\n',encoding='utf8')
    def handle(req):
        payload=json.loads(json.loads(req.content)['messages'][1]['content'])
        if 'registry' in payload:return response([])
        if 'pairs' in payload:return response([{'pair':x['pair'],'conflict':False} for x in payload['pairs']])
        if 'requirements' not in payload:return response(critic_answer(payload))
        group=payload['requirements']; result=[]
        for r in group:
            reason=('Неопределённый термин «и т. д.»' if r['id']=='REQ-001' else 'Неопределённый термин «быстро»') if len(group)==2 else 'Требуется уточнение.'
            result.append({'id':r['id'],'testability':'needs_clarification','reason':reason,'criteria':{k:'unknown' for k in CRITERIA}})
        return response({'verdicts':result,'findings':[]})
    llm=LLM(routes=[Provider('mock','http://localhost/v1','mock')],transport=httpx.MockTransport(handle))
    try:d=audit(p,orch=SimpleNamespace(llm=llm))
    finally:llm.close()
    assert d['coverage']['individual_checked']==2
    assert 'обоснование ссылается на текст другого ID' in markdown(d)
    assert all(r['assessment_reason']=='Требуется уточнение.' for r in d['requirements'])
