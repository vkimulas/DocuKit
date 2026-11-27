import io, os, json
import numpy as np
from fastapi.testclient import TestClient
from tz_agent.storage import JobStore
from tz_agent.models import AnalysisState, Issue, Severity, SectionScore
from tz_agent.agents.reporter import compute_overall
from tz_agent.llm import LLM, LLMError, providers
from tz_agent.agents.quality import RequirementsQualityAgent
from tz_agent.retrieval import KnowledgeDoc, KnowledgeIndex
from tz_agent import TZOrchestrator
from tz_agent.exporting import docx_report,pdf_report
from server import app
from test_studio import wait

def test_storage_restart(tmp_path):
    p=tmp_path/'db.sqlite';store=JobStore(p)
    s=AnalysisState(raw_text='Тестовый документ',title='Тест',overall_score=42)
    j={'id':'a','created':1,'kind':'analysis','status':'done','result':{'state':s.model_dump(mode='json')},'knowledge':[KnowledgeDoc(name='policy',text='Справка')],'state':s,'parent':None}
    store.save(j);store.save({'id':'b','created':2,'kind':'analysis','status':'running','knowledge':[]})
    reopened=JobStore(p);reopened.recover();assert reopened.get('a')['state']==s
    assert reopened.get('a')['knowledge'][0].text=='Справка'
    assert reopened.get('b')['status']=='error' and reopened.list()[1]['score']==42
    reopened.clear();assert not reopened.list()

def test_archive_api_and_export():
    c=TestClient(app); jid=c.post('/api/analyze',json={'text':'# Требования\n- Система должна быстро выполнять перевод.'}).json()['id'];j=wait(jid)
    assert any(x['id']==jid for x in c.get('/api/history').json())
    from server import JOBS,LOCK
    with LOCK: JOBS.pop(jid,None)
    assert c.get('/api/jobs/'+jid).json()['result']==j['result']
    from docx import Document
    from pypdf import PdfReader
    doc=c.get(f'/api/jobs/{jid}/report/docx');pdf=c.get(f'/api/jobs/{jid}/report/pdf')
    assert doc.status_code==pdf.status_code==200
    assert 'Отчёт о качестве' in Document(io.BytesIO(doc.content)).paragraphs[0].text
    assert 'Отчёт о качестве' in PdfReader(io.BytesIO(pdf.content)).pages[0].extract_text()

def test_long_document_full_rules():
    text='# Требования\n'+'\n'.join(f'- Система должна отображать уникальный код записи номер {i:04d} в отчёте с полем {i*17}.' for i in range(275))+'\n- Система должна быстро выполнять перевод.'
    with_llm=LLM(routes=[])
    try:s=TZOrchestrator(with_llm).analyze(text)
    finally:with_llm.close()
    assert len(s.requirements)==276
    assert any(i.category=='ambiguity' and i.location=='REQ-276' for i in s.issues)
    assert any(t.requirement_id=='REQ-276' for t in s.tests)

def test_partial_batch_keeps_valid_findings():
    from tz_agent.models import Requirement
    class Fake:
        enabled=True
        calls=0
        def chat_json(self,*args):
            self.calls+=1
            if self.calls>1:raise LLMError('quota')
            return [{'req_id':'REQ-001','category':'infeasible','severity':'major','title':'Проверка','description':'Вопрос реализации'}]
    s=AnalysisState(raw_text='test',requirements=[Requirement(id=f'REQ-{i:03}',section_id='S',text=f'Система должна показывать запись {i}') for i in range(1,42)])
    RequirementsQualityAgent(Fake()).run(s)
    assert any(i.agent=='quality+llm' for i in s.issues)
    assert any('пропущен' in t for t in s.trace)

def test_semantic_search_and_fallback():
    class Encoder:
        def encode(self,texts,normalize_embeddings=True):
            return np.array([[1.,0.] if ('apple' in t or 'яблоко' in t) else [0.,1.] for t in texts])
    kb=KnowledgeIndex([KnowledgeDoc(name='fruit',text='яблоко'),KnowledgeDoc(name='car',text='автомобиль')],embedding=Encoder())
    assert kb.search('apple')[0].source=='fruit' and kb.mode=='hybrid-local-embeddings'
    kb=KnowledgeIndex([KnowledgeDoc(name='policy',text='Криптографическая защита.')]);assert kb.search('encryption')
    assert not kb.search('созвездие')

def test_scoring_repeatable_and_hypotheses_separate():
    s=AnalysisState(raw_text='doc',scores=[SectionScore(name='Ясность требований',score=90)],issues=[Issue(agent='quality+llm',category='ambiguity',severity=Severity.critical,title='x',description='x')]);assert compute_overall(s)==90
    assert compute_overall(s)==90 and s.scoring['critical_llm_hypotheses']==1
    s.issues[0].agent='quality';assert compute_overall(s)==79

def test_cloud_consent_legacy(monkeypatch):
    from tz_agent.config import settings
    monkeypatch.setattr(settings,'api_key','test');monkeypatch.setattr(settings,'base_url','https://example.com/v1')
    monkeypatch.setenv('FORCE_OFFLINE','0');monkeypatch.setenv('LLM_ROUTER','0');monkeypatch.setenv('LLM_ALLOW_CLOUD','0')
    assert not providers()
    monkeypatch.setenv('LLM_ALLOW_CLOUD','1');assert providers() and not providers(True)

def test_exact_duplicates_across_document():
    from tz_agent.agents.consistency import ConsistencyAgent
    from tz_agent.models import Requirement
    s=AnalysisState(raw_text='test',requirements=[Requirement(id=f'REQ-{i:03}',section_id='S',text=f'Система должна хранить поле с номером {i}.') for i in range(1,80)])
    s.requirements.append(Requirement(id='REQ-080',section_id='S',text=s.requirements[0].text))
    llm=LLM(routes=[])
    try:ConsistencyAgent(llm).run_rules(s)
    finally:llm.close()
    duplicates=[i for i in s.issues if i.category=='duplicate']
    assert len(duplicates)==1 and 'REQ-080' in duplicates[0].location

def test_version_cannot_change_privacy():
    c=TestClient(app); jid=c.post('/api/analyze',json={'text':'# ТЗ\n- Система должна работать.'}).json()['id'];wait(jid)
    assert c.post('/api/analyze',json={'text':'# ТЗ\n- Система должна работать.','parent':jid,'local_only':False}).status_code==422
