"""Optional LLM comparison with user-supplied knowledge. Grounded in two exact quotes."""
from .base import BaseAgent
from ..models import Issue, Severity
from ..llm import LLMError
from ..batching import batches

class PolicyAgent(BaseAgent):
    name='policy'
    def compare(self,state,index):
        if not self.llm.enabled or not index.chunks: return
        pairs=[]
        for r in state.requirements:
            hits=index.search(r.text,k=2)
            if hits: pairs.append((r,hits))
        # Bounded semantic review. Retrieval alone is never a policy finding.
        checked=0; added=0
        for batch in batches(pairs,10,16000,lambda pair:pair[0].text+" ".join(h.quote for h in pair[1])):
            valid={r.id:(r,{h.id:h for h in hits}) for r,hits in batch}
            try:
                data=self.llm.chat_json('Сравни требование с предоставленными справочными фрагментами. Только конкретное потенциальное несоответствие, не совпадение слов. Не делай юридических заключений, применимость неизвестна. Для каждого верни req_id, reference_id, source_quote (точная непустая подстрока справки), title, description, question. JSON массив; пустой если нет оснований.',self.dumps([{'req_id':r.id,'requirement':r.text,'references':[h.model_dump() for h in hits]} for r,hits in batch]))
                if not isinstance(data,list): raise ValueError()
                seen=set()
                for x in data[:20]:
                    if not isinstance(x,dict) or not isinstance(x.get('req_id'),str) or x['req_id'] not in valid: continue
                    r,refs=valid[x['req_id']]; rid=x.get('reference_id'); quote=x.get('source_quote')
                    if not isinstance(rid,str) or rid not in refs or not isinstance(quote,str) or len(quote.strip())<8 or quote not in refs[rid].quote: continue
                    if not all(isinstance(x.get(k),str) and x[k].strip() for k in ('title','description','question')) or (r.id,rid) in seen: continue
                    seen.add((r.id,rid)); h=refs[rid]
                    issue=state.add_issue(Issue(agent='policy+llm',category='policy:potential_conflict',severity=Severity.major,title=x['title'][:300],description=x['description'][:1500]+' Применимость справочного документа необходимо подтвердить.',location=r.id,evidence=r.text,suggestion=x['question'][:1000],standard_ref='Предоставленная база знаний: '+h.source))
                    state.references[issue.id]=[h]; added+=1
                checked+=len(batch)
            except (LLMError,ValueError,TypeError,AttributeError,KeyError): state.log('[policy] LLM-проход пропущен; поиск по справкам сохранён');break
        state.log(f'[policy] проверено пар: {checked}/{len(pairs)}; гипотез несоответствия: {added}')
