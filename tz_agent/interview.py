"""Adaptive clarification, with explicit answers and bounded rounds. No score changes."""
from __future__ import annotations
import re
from .models import Question
from .llm import LLMError

UNCERTAIN=re.compile(r'^(?:да|нет|ок|хорошо|не знаю|уточним|согласуем|нужно согласовать|потом|tbd)[.! ]*$|другое \(укажите\)',re.I)

def followups(state, questions, answers, round_no, llm):
    byid={q.id:q for q in questions}; issues={i.id:i for i in state.issues}
    old={q.parent_id for q in questions if q.parent_id}; candidates=[]
    for q in questions:
        a=answers.get(q.id,'').strip()
        if not a or q.id in old: continue
        linked=[issues[i] for i in q.issue_ids if i in issues]
        categories={i.category for i in linked}; text=None
        if UNCERTAIN.search(a):
            text=f'Вы ответили «{a}». Какое точное правило можно записать в ТЗ вместо этого ответа? Укажите условие и ожидаемый результат.'
        elif 'contradiction' in categories:
            text='Какой из конфликтующих пунктов нужно заменить? Приведите согласованные формулировки обоих пунктов и область действия каждого.'
        elif any(c in categories for c in ('ambiguity','not_verifiable','domain:performance','domain:availability')) and not re.search(r'\d',a):
            text='Укажите числовой порог, единицу измерения и условия проверки для выбранного варианта.'
        elif 'domain:idempotency' in categories and not re.search(r'таймаут|повтор|дубликат|один раз',a,re.I):
            text='Что происходит с повторным запросом после таймаута, если первая операция уже выполнена? Укажите ожидаемый результат.'
        if text: candidates.append(Question(text=text,why='Ответ ещё не даёт однозначного проверяемого требования.',issue_ids=q.issue_ids,priority=q.priority,parent_id=q.id))
    if llm.enabled:
        try:
            data=llm.chat_json('Ты проводишь интервью с заказчиком. На основе ответов задай только необходимые новые уточняющие вопросы, не повторяй ранее заданные, не изобретай требования. Если ответ достаточен, не задавай вопрос. JSON массив {parent_id,text,why}.',str({'questions':[q.model_dump() for q in questions if q.id in answers and q.id not in old], 'answers':answers,'issues':[i.model_dump(mode='json') for i in state.issues]}))
            if not isinstance(data,list): raise ValueError()
            existing={q.parent_id for q in candidates}
            for x in data:
                if not isinstance(x,dict): continue
                parent=x.get('parent_id'); q=byid.get(parent) if isinstance(parent,str) else None
                if not q or parent in old or parent in existing or not answers.get(parent,'').strip(): continue
                t=x.get('text'); why=x.get('why')
                if not isinstance(t,str) or not t.strip() or not isinstance(why,str) or not why.strip(): continue
                if t.casefold().strip() in {v.text.casefold().strip() for v in questions}: continue
                candidates.append(Question(text=t[:1000],why=why[:1000],issue_ids=q.issue_ids,priority=q.priority,parent_id=parent));existing.add(parent)
        except (LLMError,ValueError,TypeError,KeyError,AttributeError): pass
    candidates.sort(key=lambda q:q.priority)
    out=candidates[:min(6,max(0,50-len(questions)))]
    for n,q in enumerate(out,1): q.id=f'F{round_no}-{n}'
    return out
