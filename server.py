"""Local-first single-user API with persistent SQLite jobs."""
from concurrent.futures import ThreadPoolExecutor
from threading import RLock, Event
from uuid import uuid4
from pathlib import Path
from time import time
import logging, os, difflib, zipfile, io
from fastapi import FastAPI, HTTPException, UploadFile, File, Request, Form
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from tz_agent import TZOrchestrator
from tz_agent.parsing import read_bytes
from tz_agent.profile import P
from tz_agent.insights import insights, comparison
from tz_agent.retrieval import KnowledgeDoc
from tz_agent.llm import providers
from tz_agent.interview import followups
from tz_agent.models import Question
from tz_agent.storage import JobStore

ROOT=Path(__file__).resolve().parent
app=FastAPI(title='DocuKit',version='0.15.0')
app.mount('/assets',StaticFiles(directory=ROOT/'web'),name='assets')
LOCK=RLock(); JOBS={}; POOL=ThreadPoolExecutor(max_workers=1)
MAX_JOBS=16; TTL=7200; MAX_UPLOAD=8*1024*1024
STORE=JobStore(os.getenv("SPECGUARD_DB",str(ROOT/"data"/"studio.sqlite3")))
STORE.recover()
class TextInput(BaseModel):
    text:str=Field(min_length=1,max_length=P['max_chars'])
    parent:str|None=None
    knowledge:list[KnowledgeDoc]|None=Field(default=None,max_length=8)
    local_only:bool|None=None
class Answers(BaseModel):
    answers:dict[str,str]=Field(max_length=50)
    interview_id:str|None=None

@app.middleware('http')
async def local_guard(request:Request, call_next):
    if request.url.hostname not in ('127.0.0.1','localhost','::1','testserver'):
        return JSONResponse({'detail':'Local host only'},403)
    # Prevent cross-site requests to the local service. Not a substitute for authentication.
    if request.method not in ('GET','HEAD','OPTIONS'):
        origin=request.headers.get('origin')
        if origin and origin not in ('http://'+request.headers.get('host',''), 'https://'+request.headers.get('host','')):
            return JSONResponse({'detail':'Cross-origin request blocked'},403)
    response=await call_next(request)
    response.headers['X-Content-Type-Options']='nosniff'
    response.headers['Cache-Control']='no-store'
    response.headers['Content-Security-Policy']="default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
    return response

def get_job(jid,done=False):
    with LOCK:
        j=JOBS.get(jid) or STORE.get(jid)
        if not j: raise HTTPException(404,'Анализ не найден или истёк')
        if done and j['status']!='done': raise HTTPException(409,'Анализ ещё не завершён')
        return j

def submit(kind,text=None,parent=None,answers=None,knowledge=None,local_only=None,interview=None):
    with LOCK:
        for key in list(JOBS):
            if JOBS[key]['status'] not in ('queued','running') and time()-JOBS[key]['created']>TTL: del JOBS[key]
        if sum(j['status'] in ('queued','running') for j in JOBS.values())>=3: raise HTTPException(429,'Очередь заполнена')
        prior=get_job(parent,True) if parent else None
        before=prior['state'] if prior else None
        docs=knowledge if knowledge is not None else (prior.get('knowledge',[]) if prior else [])
        private=local_only if local_only is not None else (prior.get('local_only',True) if prior else True)
        if len(JOBS)>=MAX_JOBS:
            old=next((k for k,v in JOBS.items() if v['status'] not in ('queued','running') and k!=parent),None)
            if old: del JOBS[old]
            else: raise HTTPException(429,'Очередь заполнена')
        jid=uuid4().hex
        j={'id':jid,'kind':kind,'parent':parent,'created':time(),'status':'queued','stages':{},'result':None,'knowledge':docs,'local_only':private}
        STORE.save(j)
        JOBS[jid]=j
    def progress(stage,status):
        with LOCK: j['stages'][stage]=status
    def run():
        with LOCK:
            j['status']='running'; STORE.save(j)
        try:
            orch=TZOrchestrator(knowledge=docs,local_only=private)
            if kind=='interview':
                progress('interview','running')
                qs=[Question.model_validate(q) for q in interview['questions']] if interview else before.questions
                rnd=(interview['round'] if interview else 0)+1
                new=followups(before,qs,answers,rnd,orch.llm)
                result={'round':rnd,'questions':[q.model_dump(mode='json') for q in qs+new],'answers':answers,'new_count':len(new),'llm_events':orch.llm.events}
                progress('interview','done')
                with LOCK:
                    j.update(result=result,status='done'); STORE.save(j)
            elif kind=='proposal':
                progress('refiner','running')
                review_state=before.model_copy(update={"questions":[Question.model_validate(q) for q in interview["questions"]]},deep=True) if interview else before
                reviewed,proposed=orch.propose_answers(review_state,answers)
                result={'text':proposed,'decisions':reviewed.decisions,'changes':reviewed.improved_requirements,'diff':list(difflib.unified_diff(before.raw_text.splitlines(),proposed.splitlines(),lineterm=''))}
                progress('refiner','done')
                with LOCK:
                    j.update(result=result,status='done'); STORE.save(j)
            else:
                state=orch.analyze(text,progress=progress)
                result={'state':state.model_dump(mode='json'),'insights':insights(state),'comparison':comparison(before,state) if before else None}
                with LOCK:
                    j.update(result=result,state=state,status='done'); STORE.save(j)
        except Exception as e:
            logging.exception('Job failed')
            with LOCK:
                j.update(status='error',error=str(e) if isinstance(e,ValueError) else 'Ошибка обработки. Проверьте журнал сервера.'); STORE.save(j)
        finally:
            if 'orch' in locals(): orch.llm.close()
    POOL.submit(run)
    return {'id':jid}

@app.get('/')
def home(): return FileResponse(ROOT/'web/contest.html')
@app.get('/studio')
def legacy_studio(): return FileResponse(ROOT/'web/index.html')
@app.get('/api/config')
def config():
    from tz_agent.config import settings
    routes=providers()
    return {'profile':P['name'],'max_chars':P['max_chars'],'mode':'LLM configured' if routes else 'Правила (offline)','model':', '.join(p.name+':'+p.model for p in routes) or None,'providers':[{'name':p.name,'model':p.model,'local':p.local} for p in routes],'sample':(ROOT/'samples/sample_tz_fintech.md').read_text(encoding='utf8')}
@app.post('/api/parse')
async def parse(file:UploadFile=File(...), knowledge:bool=False):
    name=file.filename or ''; ext=Path(name).suffix.lower()
    if ext not in ('.txt','.md','.pdf','.docx'): raise HTTPException(415,'Поддерживаются TXT, MD, PDF, DOCX')
    data=await file.read(MAX_UPLOAD+1)
    await file.close()
    if len(data)>MAX_UPLOAD: raise HTTPException(413,'Максимум 8 МБ')
    try:
        if ext=='.docx':
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                if sum(x.file_size for x in z.infolist())>32*1024*1024: raise ValueError('DOCX слишком большой после распаковки')
        text=read_bytes(data,name)
    except ValueError as e: raise HTTPException(422,str(e))
    except Exception: raise HTTPException(422,'Не удалось прочитать документ')
    if not text.strip(): raise HTTPException(422,'Нет текстового слоя; OCR не поддерживается')
    if len(text)>(80000 if knowledge else P['max_chars']): raise HTTPException(413,'Документ превышает лимит символов; разделите на части')
    return {'text':text,'name':name}
@app.post('/api/analyze',status_code=202)
def analyze(body:TextInput):
    if not body.text.strip(): raise HTTPException(422,'Введите текст ТЗ')
    if body.parent:
        if 'state' not in get_job(body.parent,True): raise HTTPException(400,'Родитель должен быть анализом')
        if body.local_only is not None or body.knowledge is not None: raise HTTPException(422,'Новая версия наследует справки и режим конфиденциальности; для изменения начните новый анализ')
    if body.knowledge and sum(len(d.text) for d in body.knowledge)>160000: raise HTTPException(413,'База знаний: максимум 160000 символов')
    return submit('analysis',body.text,body.parent,knowledge=body.knowledge,local_only=body.local_only)
def validate_answers(jid,body):
    j=get_job(jid,True)
    if 'state' not in j: raise HTTPException(400,'Нужен результат анализа')
    interview=None
    if body.interview_id:
        ij=get_job(body.interview_id,True)
        if ij['kind']!='interview' or ij['parent']!=jid: raise HTTPException(400,'Чужой раунд интервью')
        interview=ij['result']
    valid={q['id'] for q in interview['questions']} if interview else {q.id for q in j['state'].questions}
    if not set(body.answers)<=valid or any(len(v)>2000 for v in body.answers.values()): raise HTTPException(422,'Некорректные ответы')
    if not any(v.strip() for v in body.answers.values()): raise HTTPException(422,'Заполните хотя бы один ответ')
    return interview
@app.post('/api/jobs/{jid}/interview',status_code=202)
def interview_round(jid:str,body:Answers):
    interview=validate_answers(jid,body)
    if interview and interview['round']>=3: raise HTTPException(422,'Лимит: три раунда уточнений')
    # Earlier answers are immutable during a round chain; edit by restarting the interview.
    if interview and any(body.answers.get(k)!=v for k,v in interview['answers'].items()): raise HTTPException(422,'Для изменения предыдущего ответа начните интервью заново')
    return submit('interview',parent=jid,answers=body.answers,interview=interview)
@app.post('/api/jobs/{jid}/propose',status_code=202)
def propose(jid:str,body:Answers):
    interview=validate_answers(jid,body)
    if interview and any(body.answers.get(k)!=v for k,v in interview['answers'].items()): raise HTTPException(422,'Для изменения предыдущего ответа начните интервью заново')
    return submit('proposal',parent=jid,answers=body.answers,interview=interview)
@app.get('/api/jobs/{jid}')
def status(jid:str):
    j=get_job(jid)
    with LOCK: return {k:v for k,v in j.items() if k not in ('state','knowledge')}
@app.get('/api/jobs/{jid}/report')
def report(jid:str):
    j=get_job(jid,True)
    if 'state' not in j: raise HTTPException(400,'Нужен анализ')
    c=j['result']['comparison']
    from tz_agent.agents.reporter import to_markdown
    return PlainTextResponse(to_markdown(j['state'],c['before'] if c else None),headers={'Content-Disposition':'attachment; filename="specguard-report.md"'})
@app.get('/api/jobs/{jid}/json')
def export(jid:str):
    j=get_job(jid,True)
    return JSONResponse(j['result'],headers={'Content-Disposition':'attachment; filename="specguard-analysis.json"'})

@app.get('/api/benchmark')
def benchmark_results():
    import json
    return json.loads((ROOT/'benchmark/results_offline.json').read_text(encoding='utf8'))

@app.get('/api/history')
def history():
    with LOCK: return STORE.list()

@app.delete('/api/history')
def clear_history():
    with LOCK:
        if any(j['status'] in ('queued','running') for j in JOBS.values()): raise HTTPException(409,'Дождитесь завершения обработки')
        STORE.clear(); JOBS.clear()
    return {'cleared':True}

@app.get('/api/jobs/{jid}/report/{fmt}')
def office_report(jid:str,fmt:str):
    from fastapi.responses import Response
    from tz_agent.exporting import docx_report,pdf_report
    j=get_job(jid,True)
    if 'state' not in j:raise HTTPException(400,'Нужен анализ')
    if fmt not in ('docx','pdf'):raise HTTPException(404,'Формат не поддерживается')
    c=j['result']['comparison']
    try: data=(docx_report if fmt=='docx' else pdf_report)(j['state'],c['before'] if c else None)
    except ValueError as e:raise HTTPException(422,str(e))
    return Response(data,media_type='application/pdf' if fmt=='pdf' else 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',headers={'Content-Disposition':f'attachment; filename="specguard-report.{fmt}"'})

@app.get('/api/benchmark/holdout')
def holdout():
    import json
    return json.loads((ROOT/'benchmark/results_holdout_v05.json').read_text(encoding='utf8'))

# Same audit() as agent.py. Original bytes are retained only during the job.
# Contest jobs are bounded in memory, independent of legacy SQLite workflows.
CONTEST={}
@app.post('/api/contest',status_code=202)
async def contest_submit(file:UploadFile=File(...), context:UploadFile|None=File(None), allow_cloud:bool=Form(False), offline:bool=Form(False)):
    import tempfile
    from tz_agent.llm import LLM
    from tz_agent.competition import audit
    from types import SimpleNamespace
    async def load(f):
        name=Path((f.filename or '').replace('\\','/')).name
        if Path(name).suffix.lower() not in ('.pdf','.md','.txt','.docx'):raise HTTPException(415,'Поддерживаются PDF, MD, TXT, DOCX')
        data=await f.read(MAX_UPLOAD+1); await f.close()
        if len(data)>MAX_UPLOAD:raise HTTPException(413,'Максимум 8 МБ')
        if name.lower().endswith('.docx'):
            try:
                with zipfile.ZipFile(io.BytesIO(data)) as z:
                    if sum(x.file_size for x in z.infolist())>32*1024*1024:raise ValueError()
            except (ValueError,zipfile.BadZipFile):raise HTTPException(422,'Недопустимый DOCX')
        return name,data
    name,data=await load(file); ctx=await load(context) if context else None
    if not offline and not providers(local_only=not allow_cloud):raise HTTPException(422,'Нет разрешённой LLM. Настройте .env и при необходимости разрешите облако. Для правил включите диагностику.')
    with LOCK:
        for k in list(CONTEST):
            if CONTEST[k]['status'] not in ('queued','running') and time()-CONTEST[k]['created']>TTL:del CONTEST[k]
        if sum(j['status'] in ('queued','running') for j in CONTEST.values())>=2:raise HTTPException(429,'Очередь конкурса заполнена')
        if len(CONTEST)>=8:
            k=next(k for k,j in CONTEST.items() if j['status'] not in ('queued','running'));del CONTEST[k]
        jid=uuid4().hex; j={'status':'queued','created':time(),'cancel':Event(),'progress':{}};CONTEST[jid]=j
    def run_contest():
        j['status']='running'; llm=None
        def progress(snapshot):
            with LOCK:j['progress']=snapshot
        try:
            with tempfile.TemporaryDirectory(prefix='specguard-contest-') as tmp:
                p=Path(tmp)/name;p.write_bytes(data); cp=None
                if ctx:
                    folder=Path(tmp)/'context';folder.mkdir();cp=folder/ctx[0];cp.write_bytes(ctx[1])
                llm=LLM(routes=[] if offline else None,local_only=not allow_cloud,progress=progress,cancel=j['cancel'])
                result=audit(p,context=cp,orch=SimpleNamespace(llm=llm))
                with LOCK:
                    if j['cancel'].is_set():
                        result['summary']['partial']=True;result['passport']['mode']+='; отменено пользователем';result['trace'].append('[cancel] Отменено пользователем; результаты неполные.')
                    j.update(result=result,status='done')
        except Exception as e:
            logging.exception('Contest audit failed');j.update(status='error',error=str(e) if isinstance(e,ValueError) else 'Ошибка чтения или анализа документа. Проверьте формат и журнал.')
        finally:
            if llm:llm.close()
    POOL.submit(run_contest);return {'id':jid}

def contest_job(jid):
    with LOCK:
        j=CONTEST.get(jid)
        if not j:raise HTTPException(404,'Конкурсный прогон не найден')
        return j
@app.get('/api/contest/{jid}')
def contest_status(jid:str):
    j=contest_job(jid)
    return {'status':j['status'],'progress':j.get('progress',{}),'elapsed':round(time()-j['created'],1),'cancel_requested':j['cancel'].is_set(),**({'error':j['error']} if j['status']=='error' else {}),**({k:j['result'][k] for k in ('summary','passport','coverage','findings','trace')} if j['status']=='done' else {})}
@app.post('/api/contest/{jid}/cancel')
def contest_cancel(jid:str):
    j=contest_job(jid)
    if j['status'] in ('queued','running'):j['cancel'].set()
    return {'status':j['status'],'cancel_requested':j['cancel'].is_set()}

@app.post('/api/contest/check')
def contest_check(allow_cloud:bool=Form(False)):
    from tz_agent.llm import LLM,LLMError
    llm=LLM(local_only=not allow_cloud)
    # Connectivity test sends no document; one bounded request, no retries.
    llm.retries=0;llm.deadline=min(llm.deadline,__import__('time').monotonic()+30)
    try:
        result=llm.chat_json('Return exactly {"ok":true}.','Synthetic connectivity test. No document.')
        return {'ok':isinstance(result,dict) and result.get('ok') is True,'events':llm.events,'tokens':llm.tokens}
    except LLMError as e:return {'ok':False,'error':str(e),'events':llm.events}
    finally:llm.close()

@app.get('/api/contest/{jid}/{fmt}')
def contest_download(jid:str,fmt:str):
    from tz_agent.competition import markdown,html_report
    import json
    j=contest_job(jid)
    if j['status']!='done':raise HTTPException(409,'Анализ не завершён')
    d=j['result'];prefix='diagnostic' if d['summary']['partial'] else 'report'
    functions={'md':(markdown,'text/markdown'),'html':(html_report,'text/html'),'json':(lambda x:json.dumps(x,ensure_ascii=False,indent=2),'application/json')}
    if fmt not in functions:raise HTTPException(404,'Неизвестный формат')
    fn,media=functions[fmt];return Response(fn(d),media_type=media,headers={'Content-Disposition':f'attachment; filename="specguard-{prefix}.{fmt}"'})
