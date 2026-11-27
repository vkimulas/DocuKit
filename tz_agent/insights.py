"""Deterministic traceability and version comparison. No model-generated claims."""
import re
from collections import Counter, defaultdict
from hashlib import sha256

def fingerprint(text):
    return sha256(' '.join(text.casefold().split()).encode()).hexdigest()[:16]

def anchors(text, quote):
    result=[]; start=0
    if not quote: return result
    while len(result)<10:
        pos=text.find(quote,start)
        if pos<0: break
        result.append({'start':pos,'end':pos+len(quote),'line':text.count('\n',0,pos)+1,'end_line':text.count('\n',0,pos+len(quote))+1})
        start=pos+len(quote)
    return result

def issue_key(issue, state):
    reqs={r.id:fingerprint(r.text) for r in state.requirements}
    locs=sorted(reqs[x] for x in re.findall(r'REQ-\d+',issue.location or '') if x in reqs)
    return (issue.category,issue.title.casefold(),tuple(locs) or tuple(fingerprint(q) for q in issue.evidence_quotes))

def comparison(before,after):
    a=Counter(issue_key(i,before) for i in before.issues); b=Counter(issue_key(i,after) for i in after.issues)
    return {'before':before.overall_score,'after':after.overall_score,'delta':round(after.overall_score-before.overall_score,1), 'not_repeated':sum((a-b).values()),'new_or_changed':sum((b-a).values()),'persistent':sum((a&b).values()),'comparable_mode':before.mode==after.mode and before.scoring.get('version')==after.scoring.get('version')}

def insights(state):
    issues=defaultdict(list); tests=defaultdict(list); questions=defaultdict(list)
    for i in state.issues:
        for rid in set(re.findall(r'REQ-\d+',i.location or '')): issues[rid].append(i.id)
    for t in state.tests: tests[t.requirement_id].append(t.id)
    for q in state.questions:
        for iid in q.issue_ids: questions[iid].append(q.id)
    return {'sources':{i.id:[{'quote':q,'occurrences':anchors(state.raw_text,q)} for q in i.evidence_quotes] for i in state.issues}, 'matrix':[{'id':r.id,'text':r.text,'section_id':r.section_id,'sources':anchors(state.raw_text,r.text),'issues':issues[r.id],'tests':tests[r.id], 'questions':sorted({qid for iid in issues[r.id] for qid in questions[iid]})} for r in state.requirements], 'issue_question_coverage':len(questions), 'critical_without_question':[i.id for i in state.issues if i.severity.value=='critical' and not questions[i.id]], 'requirements_with_tests':sum(bool(tests[r.id]) for r in state.requirements)}
