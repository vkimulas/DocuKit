import os,json,time
import httpx
from fastapi.testclient import TestClient
from tz_agent.llm import LLM,Provider,providers,LLMError
from tz_agent.retrieval import KnowledgeDoc,KnowledgeIndex
from tz_agent.models import AnalysisState,Issue,Severity,Requirement,Question
from tz_agent.agents.critic import CriticAgent
from tz_agent.agents.policy import PolicyAgent
from tz_agent.interview import followups
from tz_agent import TZOrchestrator
from server import app
from benchmark.run import run_benchmark

def response(raw): return httpx.Response(200,json={'choices':[{'message':{'content':raw}}],'usage':{'total_tokens':12}})
def test_router_failover(monkeypatch):
    monkeypatch.setenv('LLM_MAX_CALLS','6'); seen=[]
    def handle(req):
        seen.append(req.url.host)
        if req.url.host=='a.example': return httpx.Response(429)
        if req.url.host=='b.example': return response('not json')
        return response('[{"ok":true}]')
    routes=[Provider('a','https://a.example/v1','a','secret'),Provider('b','https://b.example/v1','b','secret'),Provider('local','http://127.0.0.1:11434/v1','local')]
    llm=LLM(routes=routes,transport=httpx.MockTransport(handle))
    try:
        assert llm.chat_json('system','input')==[{'ok':True}]
        assert seen==['a.example','b.example','127.0.0.1']
        assert llm.events[0]['status']=='HTTP 429'
        assert llm.chat_json('system','input')==[{'ok':True}]
        assert seen.count('a.example')==1
        assert all('secret' not in str(e) for e in llm.events)
    finally: llm.close()

def test_router_privacy_and_budget(monkeypatch):
    monkeypatch.setenv('FORCE_OFFLINE','0');monkeypatch.setenv('LLM_ROUTER','1');monkeypatch.setenv('LLM_ALLOW_CLOUD','0');monkeypatch.setenv('GEMINI_MODEL','test');monkeypatch.setenv('GEMINI_API_KEY','secret');monkeypatch.setenv('LLM_PROVIDER_ORDER','gemini,ollama');monkeypatch.setenv('LLM_MAX_CALLS','1')
    assert [p.name for p in providers()]==['ollama']
    monkeypatch.setenv('LLM_ALLOW_CLOUD','1');assert [p.name for p in providers()]==['gemini','ollama']; assert [p.name for p in providers(True)]==['ollama']
    llm=LLM(local_only=True,transport=httpx.MockTransport(lambda req:response('[]')))
    try:
        assert llm.chat_json('s','u')==[]
        import pytest
        with pytest.raises(LLMError):llm.chat_json('s','u')
    finally:llm.close()

def test_retrieval_exact_and_irrelevant():
    doc=KnowledgeDoc(name='Policy.txt',text='Операции платежей защищаются от повторного списания.\nКлюч идемпотентности обязателен в этом проекте.')
    kb=KnowledgeIndex([doc]);hits=kb.search('Повторное списание платежей');assert hits
    assert hits[0].quote in doc.text and hits[0].start_line==1
    assert not kb.search('астрономия кометы')
    s=TZOrchestrator(knowledge=[doc]).analyze('# Функциональные требования\n- Система должна выполнять платежи.')
    assert s.references and all(h.quote in doc.text for hits in s.references.values() for h in hits)
    assert len(s.critic_reviews)==len(s.issues)

def test_critic_does_not_delete():
    s=AnalysisState(raw_text='text',issues=[Issue(id='I',agent='quality+llm',category='ambiguity',title='x',description='x',severity=Severity.major,location='REQ-999',evidence_status='unverified')]);llm=LLM(routes=[])
    CriticAgent(llm).run(s);llm.close(); assert s.critic_reviews[0].status=='questionable' and len(s.issues)==1

def test_policy_rejects_invented_quotes():
    s=AnalysisState(raw_text='Система должна выполнять платежи.',requirements=[Requirement(id='REQ-001',section_id='S',text='Система должна выполнять платежи.')]);kb=KnowledgeIndex([KnowledgeDoc(name='Test policy',text='Все платежи должны проверяться.')]);hit=kb.search(s.raw_text)[0]
    class Fake:
        enabled=True
        def chat_json(self,*args):return [{'req_id':'REQ-001','reference_id':hit.id,'source_quote':'Несуществующая цитата','title':'x','description':'x','question':'x'},{'req_id':'REQ-001','reference_id':hit.id,'source_quote':hit.quote,'title':'Проверка платежа','description':'Не описана проверка','question':'Какая проверка?'}]
    PolicyAgent(Fake()).compare(s,kb);assert len(s.issues)==1 and s.references[s.issues[0].id][0].quote==hit.quote

def wait(c,jid):
    for _ in range(150):
        j=c.get('/api/jobs/'+jid).json()
        if j['status']=='done': return j
        assert j['status']!='error',j
        time.sleep(.03)
    raise AssertionError('timeout')
def test_interview_api_chain():
    c=TestClient(app);text='# Функциональные требования\n- Система должна быстро выполнять перевод.'
    j=wait(c,c.post('/api/analyze',json={'text':text,'local_only':True,'knowledge':[{'name':'policy','text':'Перевод должен выполняться с защитой от повторного списания.'}]}).json()['id']);s=j['result']['state'];assert s['references'] and j['stages']['critic']=='done'
    q=s['questions'][0]['id'];answers={q:'да'}
    k=wait(c,c.post('/api/jobs/'+j['id']+'/interview',json={'answers':answers}).json()['id']);f=next(x for x in k['result']['questions'] if x['parent_id']==q)
    assert k['result']['new_count']>=1 and f['issue_ids']
    assert c.post('/api/jobs/'+j['id']+'/interview',json={'answers':{q:'нет'},'interview_id':k['id']}).status_code==422
    answers[f['id']]='Система должна выполнять перевод за 2 секунды.'
    p=wait(c,c.post('/api/jobs/'+j['id']+'/propose',json={'answers':answers,'interview_id':k['id']}).json()['id']);assert len(p['result']['decisions'])==2
    assert c.get('/api/benchmark').status_code==200
    assert c.get('/api/jobs/'+j['id']+'/report').status_code==200

def test_benchmark():
    b=run_benchmark();assert b['counts']=={'TP':9,'FP':0,'FN':0,'TN':7}

def test_followup_explicit_requirement_applies():
    from tz_agent.agents.refiner import RefinerAgent
    text='Система должна быстро выполнять перевод.'
    s=AnalysisState(raw_text=text,requirements=[Requirement(id='REQ-001',section_id='S',text=text)],issues=[Issue(id='I',agent='quality',category='ambiguity',title='x',description='x',severity=Severity.major,location='REQ-001')],questions=[Question(id='Q1',text='Сколько?',why='x',issue_ids=['I'],answer='да'),Question(id='F1-1',text='Уточните порог',why='x',issue_ids=['I'],parent_id='Q1',answer='Система должна выполнять перевод за 2 секунды.')])
    llm=LLM(routes=[])
    try:
        RefinerAgent(llm).run(s)
        assert RefinerAgent.build_improved_text(s)=='Система должна выполнять перевод за 2 секунды.'
    finally:llm.close()
