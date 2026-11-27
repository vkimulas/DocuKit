"""Second-pass review. A critic verdict is advisory, never deletes evidence or issues."""
import re
from .base import BaseAgent
from ..llm import LLMError
from ..models import CriticReview

class CriticAgent(BaseAgent):
    name='critic'
    def run(self,state):
        reqs={r.id for r in state.requirements}; reviews=[]
        for i in state.issues:
            ids=set(re.findall(r'REQ-\d+',i.location or ''))
            missing=ids-reqs
            if missing: status,why='questionable','Указан несуществующий ID требования.'
            elif i.evidence_status in ('unverified','partial'): status,why='questionable','Не все заявленные цитаты подтверждены.'
            elif i.category=='contradiction' and len(ids)<2: status,why='questionable','Для конфликта нужны как минимум два связанных пункта.'
            elif i.evidence_status=='verified': status,why='grounded','Цитата присутствует; смысловая интерпретация требует проверки.'
            else: status,why='needs_review','Пробел документа или вывод без прямой цитаты; проверьте применимость.'
            reviews.append(CriticReview(issue_id=i.id,status=status,reason=why))
        if self.llm.enabled:
            lookup={r.id:r.text for r in state.requirements}
            # Review bounded batches. Send full document when evaluating absence claims.
            def process(batch,depth=0):
                if not batch or (hasattr(self.llm,'stopped') and self.llm.stopped()) or getattr(self.llm,'calls',0)>=getattr(self.llm,'limit',10**9):return
                allowed={i.id for i in batch}; seen=set()
                prompt='Ты независимый рецензент. Не доверяй выводам предыдущих агентов. Проверяй цитаты, область действия, ложные срабатывания, применимость справок. Не подтверждай обязательность норм. Отвечай на русском языке. Верни JSON массив {issue_id,status: supported|questionable|needs_review,reason}. По одному заключению на каждый ID.'
                payload=self.dumps({'document':state.raw_text if len(state.raw_text)<=30000 else None,'document_scope': 'full' if len(state.raw_text)<=30000 else 'local context only: absence claims cannot be confirmed','requirement_context':{rid:lookup[rid] for i in batch for rid in re.findall(r'REQ-\d+',i.location or '') if rid in lookup},'issues':[i.model_dump(mode='json') for i in batch],'retrieved_references':{i.id:[r.model_dump() for r in state.references.get(i.id,[])] for i in batch}})
                key=self.llm.cache_key(prompt,payload) if hasattr(self.llm,'cache_key') else None
                try:
                    data=self.llm.cached(key) if key else None
                    if data is None:data=self.llm.chat_json(prompt,payload)
                    if not isinstance(data,list):raise ValueError()
                    for item in data:
                        if not isinstance(item,dict) or not isinstance(item.get('issue_id'),str) or item['issue_id'] not in allowed or item['issue_id'] in seen or item.get('status') not in ('supported','questionable','needs_review') or not isinstance(item.get('reason'),str) or not item['reason'].strip():continue
                        seen.add(item['issue_id']);old=next(r for r in reviews if r.issue_id==item['issue_id'])
                        old.semantic_status=('needs_review' if len(state.raw_text)>30000 and not next(i for i in batch if i.id==item['issue_id']).evidence_quotes and item['status']=='supported' else item['status']);old.semantic_reason=item['reason'][:1000]
                    if seen==allowed and key:self.llm.save_cache(key,data)
                except (LLMError,ValueError,TypeError,KeyError,AttributeError) as exc:state.log('[critic] ошибка пакета: '+(str(exc) if isinstance(exc,LLMError) else type(exc).__name__)+'; структурная проверка сохранена')
                if hasattr(self.llm,'notify'):self.llm.notify(critic_checked=sum(bool(r.semantic_status) for r in reviews),critic_total=len(reviews))
                missing=[i for i in batch if i.id not in seen]
                if missing and depth<3:
                    if len(missing)>1:
                        mid=(len(missing)+1)//2;process(missing[:mid],depth+1);process(missing[mid:],depth+1)
                    else:process(missing,depth+1)
            for start in range(0,len(state.issues),6):process(state.issues[start:start+6])
        state.log(f"[critic] LLM заключения: {sum(bool(r.semantic_status) for r in reviews)}/{len(reviews)}")
        state.critic_reviews=reviews
        state.log(f'[critic] перепроверено {len(reviews)} замечаний; сомнительных: {sum(r.status=="questionable" or r.semantic_status=="questionable" for r in reviews)}. Замечания не удаляются.')
        return state
