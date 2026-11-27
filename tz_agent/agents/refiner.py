"""Proposed document changes; answers themselves never count as resolved defects."""
from ..llm import LLMError
from .base import BaseAgent

class RefinerAgent(BaseAgent):
    name='refiner'
    def run(self,state):
        state.improved_requirements={}
        state.decisions=[]
        issues={i.id:i for i in state.issues}
        reqs={r.id:r for r in state.requirements}
        grouped={}; additions=[]
        for q in state.questions:
            if not q.answer or not q.answer.strip(): continue
            answer=q.answer.strip()
            state.decisions.append({'question_id':q.id,'question':q.text,'answer':answer})
            linked=[issues[x] for x in q.issue_ids if x in issues]
            locs={r for i in linked for r in (i.location or '').replace(' ','').split(',') if r in reqs}
            # Multi-location contradictions require explicit editing of both original clauses.
            if any(i.category=='contradiction' for i in linked) or len(locs)>1:
                continue
            if len(locs)==1:
                grouped.setdefault(next(iter(locs)),[]).append((q.text,answer))
            elif linked:
                additions.append((q.text,answer))
        for rid, pairs in grouped.items():
            candidate=self._propose(reqs[rid].text,pairs)
            if candidate: state.improved_requirements[rid]=candidate
        extra=[]
        for q,a in additions:
            candidate=self._propose('',[(q,a)])
            if candidate: extra.append(candidate)
        if extra: state.improved_requirements['__new__']='\n'.join('- '+x for x in extra)
        state.answers_applied=bool(state.decisions)
        state.log(f'[refiner] ответов: {len(state.decisions)}; проектов изменений: {len(state.improved_requirements)}. Конфликты требуют правки исходных пунктов.')
        return state

    def _propose(self,original,pairs):
        if self.llm.enabled:
            try:
                result=self.llm.chat('Предложи одно проверяемое требование, сохраняя смысл исходного текста. Не изобретай параметры, не изменяй непричастные условия. Если ответа недостаточно, верни ровно НЕДОСТАТОЧНО. Верни только текст требования.',self.dumps({'original':original,'answers':pairs})).strip()
                if result and result!='НЕДОСТАТОЧНО' and len(result)<=2000 and result.startswith('Система должна'): return result
            except LLMError: pass
        # Offline: accept only explicitly supplied full requirement, not keywords or arbitrary answers.
        from ..interview import UNCERTAIN
        explicit=[a for _,a in pairs if a.startswith('Система должна') and len(a)<=2000]
        if len(explicit)==1 and all(a==explicit[0] or UNCERTAIN.search(a) for _,a in pairs):
            return explicit[0]
        return None

    @staticmethod
    def build_improved_text(state):
        text=state.raw_text
        edits=[]
        for r in state.requirements:
            new=state.improved_requirements.get(r.id)
            if new and text.count(r.text)==1:
                start=text.index(r.text)
                edits.append((start,start+len(r.text),new))
        boundary=len(text)
        for start,end,new in sorted(edits,reverse=True):
            if end<=boundary:
                text=text[:start]+new+text[end:]
                boundary=start
        extra=state.improved_requirements.get('__new__','')
        if extra: text+='\n\n## Дополнительные требования (проект)\n'+extra+'\n'
        return text
