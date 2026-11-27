"""Scoped, synthetic regression benchmark, not general accuracy. Run from project root."""
import argparse,json,re,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tz_agent import TZOrchestrator
from tz_agent.llm import LLM

def run_benchmark(use_llm=False,case_file=None):
    cases=json.loads((Path(case_file) if case_file else ROOT/'benchmark/cases.json').read_text(encoding='utf8')); rows=[]
    for case in cases:
        llm=LLM(routes=[] if not use_llm else None)
        try: state=TZOrchestrator(llm).analyze(case['text'])
        finally: llm.close()
        reqs={r.id:r.text for r in state.requirements}
        for check in case['checks']:
            anchor=check.get('anchor','').casefold(); matches=[]
            for i in state.issues:
                evidence=' '.join(i.evidence_quotes+[reqs.get(r,'') for r in re.findall(r'REQ-\d+',i.location or '')]).casefold()
                if i.category==check['category'] and (not anchor or anchor in evidence): matches.append(i.id)
            predicted=bool(matches); expected=check['present']; result=('TP' if expected else 'FP') if predicted else ('FN' if expected else 'TN')
            rows.append({'case':case['id'],'category':check['category'],'expected':expected,'predicted':predicted,'result':result,'matches':matches,'mode':state.mode})
    counts={k:sum(r['result']==k for r in rows) for k in ('TP','FP','FN','TN')}; tp,fp,fn,tn=(counts[k] for k in ('TP','FP','FN','TN'))
    precision=tp/(tp+fp) if tp+fp else None;recall=tp/(tp+fn) if tp+fn else None
    f1=2*precision*recall/(precision+recall) if precision is not None and recall is not None and precision+recall else 0
    return {'scope':'Synthetic targeted binary checks only; unlabelled findings not scored. Not independent evaluation.','counts':counts,'precision':precision,'recall':recall,'f1':f1,'accuracy':(tp+tn)/len(rows),'rows':rows}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--llm',action='store_true',help='Use configured providers; synthetic documents only');p.add_argument('--output');p.add_argument('--cases');a=p.parse_args();result=run_benchmark(a.llm,a.cases);out=json.dumps(result,ensure_ascii=False,indent=2)
    if a.output: Path(a.output).write_text(out,encoding='utf8')
    print(out)
