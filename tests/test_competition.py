import json
from pathlib import Path
from tz_agent.competition import Source, locate_requirements, triage, audit, markdown, html_report
from tz_agent.models import AnalysisState, Requirement, Issue, Severity, CriticReview
from agent import main


def test_pdf_wrap_and_page_offsets(tmp_path):
    from reportlab.pdfgen import canvas
    path=tmp_path/'test.pdf'; c=canvas.Canvas(str(path))
    c.drawString(40,750,'FR-01: System must process payments');c.drawString(40,730,'within 2 seconds.');c.showPage()
    c.drawString(40,750,'FR-02: System must process payments fast.');c.save()
    assert main([str(path),str(tmp_path/'report.md'),'--offline','--json',str(tmp_path/'report.json'),'--html',str(tmp_path/'report.html')])==0
    d=json.loads((tmp_path/'report.json').read_text())
    assert d['summary']['requirements']==2 and d['summary']['located']==2
    a,b=d['requirements'];assert a['source']['page']==1 and b['source']['page']==2
    assert a['source']['original_id']=='FR-01' and b['source']['original_id']=='FR-02'
    assert a['source']['end_line']>a['source']['line']
    assert 'Паспорт прогона' in (tmp_path/'report.md').read_text() and '#p2l1' in (tmp_path/'report.html').read_text()

def test_duplicate_locations_and_false_quote(tmp_path):
    t='Система должна отправлять SMS.'; src=Source(Path('x'),[t,t],[t,t]); st=AnalysisState(raw_text=src.text,requirements=[Requirement(id=f'REQ-{n:03}',section_id='S1',text=t) for n in [1,2]])
    loc=locate_requirements(src,st);assert loc['REQ-002']['page']==2
    st.add_issue(Issue(agent='fake',category='contradiction',severity=Severity.critical,title='x',description='x',location='REQ-001, REQ-002',evidence_quotes=['неверная цитата'],evidence_status='unverified'))
    st.critic_reviews=[CriticReview(issue_id='ISS-001',status='questionable',reason='нет цитаты',semantic_status='supported')]
    f=triage(st,src,loc)[0];assert not f['blocking'] and f['status'].startswith('отложено')

def test_supported_critical_vs_candidate():
    t='Система должна быстро выполнять перевод.';src=Source(Path('x'),[t],[t]);st=AnalysisState(raw_text=t,requirements=[Requirement(id='REQ-001',section_id='S1',text=t)])
    st.add_issue(Issue(agent='quality',category='ambiguity',severity=Severity.critical,title='x',description='x',location='REQ-001',evidence_quotes=[t],evidence_status='verified'))
    loc=locate_requirements(src,st);assert not triage(st,src,loc)[0]['blocking']
    # v0.13: only a structured, consistent reviewer verdict confirms a finding.
    st.issues[0].review={'verdict':'confirmed','evidence_valid':True,'semantic_claim_valid':True,'context_checked':True,'explanation':'цитата доказывает дефект'}
    assert triage(st,src,loc)[0]['blocking']

def test_html_escape_and_protect_input(tmp_path):
    path=tmp_path/'x.md';path.write_text('# Функции\n- Система должна отображать <script>alert(42)</script>.',encoding='utf8')
    assert main([str(path),str(path),'--offline'])==1
    d=audit(path,local_only=True); h=html_report(d)
    assert '<script>alert(42)</script>' not in h and '&lt;script&gt;' in h

def test_empty_pdf(tmp_path):
    from pypdf import PdfWriter
    path=tmp_path/'empty.pdf';w=PdfWriter();w.add_blank_page(width=100,height=100);w.write(str(path))
    assert main([str(path),str(tmp_path/'out.md'),'--offline'])==1 and not (tmp_path/'out.md').exists()

def test_storage_function_not_nfr(tmp_path):
    path=tmp_path/'x.md';path.write_text('# Требования\n- Система должна хранить идентификатор операции.',encoding='utf8')
    d=audit(path,local_only=True)
    assert not any(f['category']=='not_verifiable' for f in d['findings'])
