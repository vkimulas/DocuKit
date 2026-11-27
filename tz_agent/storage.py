"""Single-user SQLite archive; no external service. Documents are stored unencrypted."""
import json, sqlite3
from pathlib import Path
from .models import AnalysisState
from .retrieval import KnowledgeDoc

class JobStore:
    def __init__(self,path):
        self.path=Path(path); self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.connect() as c:
            c.execute('CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, created REAL NOT NULL, payload TEXT NOT NULL)')
            c.execute('CREATE INDEX IF NOT EXISTS jobs_created ON jobs(created)')
            c.execute('PRAGMA journal_mode=WAL')
    def connect(self):
        from contextlib import contextmanager
        @contextmanager
        def connection():
            c=sqlite3.connect(self.path,timeout=15)
            try:
                with c: yield c
            finally: c.close()
        return connection()
    def save(self,job):
        data={k:v for k,v in job.items() if k not in ('state','knowledge')}
        data['knowledge']=[d.model_dump(mode='json') for d in job.get('knowledge',[])]
        with self.connect() as c:
            c.execute('INSERT INTO jobs VALUES (?,?,?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload',(job['id'],job['created'],json.dumps(data,ensure_ascii=False)))
    def get(self,jid):
        with self.connect() as c: row=c.execute('SELECT payload FROM jobs WHERE id=?',(jid,)).fetchone()
        if not row:return None
        j=json.loads(row[0]);j['knowledge']=[KnowledgeDoc.model_validate(x) for x in j.get('knowledge',[])]
        if j['kind']=='analysis' and j['status']=='done':j['state']=AnalysisState.model_validate(j['result']['state'])
        return j
    def list(self,limit=200):
        with self.connect() as c:
            rows=c.execute("SELECT id, created, json_extract(payload,'$.kind'),json_extract(payload,'$.status'),json_extract(payload,'$.parent'),json_extract(payload,'$.result.state.title'),json_extract(payload,'$.result.state.overall_score') FROM jobs ORDER BY created DESC LIMIT ?",(limit,)).fetchall()
        return [dict(zip(('id','created','kind','status','parent','title','score'),r)) for r in rows]
    def recover(self):
        with self.connect() as c:
            c.execute("UPDATE jobs SET payload=json_set(payload,'$.status','error','$.error','Сервер был перезапущен; запустите анализ повторно.') WHERE json_extract(payload,'$.status') IN ('queued','running')")
    def clear(self):
        with self.connect() as c: c.execute('DELETE FROM jobs')
        with self.connect() as c: c.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        with self.connect() as c: c.execute('VACUUM')
