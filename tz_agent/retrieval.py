"""Local lexical RAG: exact source spans, BM25, no embedding service or internet."""
from collections import Counter
from math import log
import re
from pydantic import BaseModel, Field

class KnowledgeDoc(BaseModel):
    name:str=Field(min_length=1,max_length=180)
    text:str=Field(min_length=1,max_length=80000)

class Reference(BaseModel):
    id:str
    source:str
    start_line:int
    end_line:int
    quote:str
    score:float
    method:str="bm25"

STOP=set('и в на с по для или не из к от до о что как это при должен должна должны система требования the a of to and for is'.split())
def tokens(text):
    # Prefix normalization for Russian inflection; exact original text is retained separately.
    return [w[:6] if len(w)>6 else w for w in re.findall(r'[\w]+',text.casefold()) if len(w)>1 and w not in STOP]

# Small bilingual domain thesaurus; transparent fallback, not an embedding model.
CONCEPTS=[('идемпотент','повторн','дублирован','idempot','duplicate','retry'),('аутентиф','авторизац','вход','authentication','login','signin'),('шифрован','криптограф','encryption','encrypt','cipher'),('резервн','восстанов','backup','restore','recovery'),('задержк','отклик','latency','response time'),('мошеннич','антифрод','fraud'),('конфиденц','персональн','privacy','personal data'),('журналир','аудит','audit','logging'),('платёж','платеж','транзакц','payment','transaction')]
def expand(text):
    low=text.casefold();out=set(tokens(text))
    for idx,group in enumerate(CONCEPTS):
        if any(w in low for w in group):out.add('concept_'+str(idx))
    return out

class KnowledgeIndex:
    def __init__(self,docs=(),embedding=None):
        self.embedding=embedding;self.vectors=None;self.mode="bm25+concepts";self.warning=None
        self.chunks=[]
        for n,d in enumerate(docs,1):
            lines=d.text.split('\n'); start=0
            while start<len(lines):
                end=start; size=0
                while end<len(lines) and end-start<12 and (size+len(lines[end])<=1800 or end==start):
                    size+=len(lines[end])+1; end+=1
                # Long single lines are split into exact spans, with same line locator.
                content='\n'.join(lines[start:end]); spans=[content[x:x+1800] for x in range(0,len(content),1800)]
                for part in spans:
                    if part.strip(): self.chunks.append((f'KB-{n}-{len(self.chunks)+1}',d.name,start+1,end,part,Counter(tokens(part))))
                start=end
        self.concepts=[expand(q) for _,_,_,_,q,_ in self.chunks]
        if self.chunks:
            try:
                if self.embedding is None:
                    from .semantic import local_encoder
                    self.embedding=local_encoder()
                if self.embedding is not None:
                    self.vectors=self.embedding.encode(["passage: "+q for _,_,_,_,q,_ in self.chunks],normalize_embeddings=True)
                    self.mode="hybrid-local-embeddings"
            except Exception as e:
                self.warning="Embeddings недоступны: "+type(e).__name__;self.vectors=None
        self.df=Counter(t for *_,c in self.chunks for t in c)
        self.avg=sum(sum(c.values()) for *_,c in self.chunks)/max(1,len(self.chunks)) or 1
    def search(self,query,k=3):
        terms=set(tokens(query)); hits=[]; n=len(self.chunks)
        concept_query=expand(query); similarities=None
        if self.vectors is not None:
            try:
                vec=self.embedding.encode(["query: "+query],normalize_embeddings=True)[0]
                similarities=self.vectors @ vec
            except Exception as e:
                self.warning="Ошибка embeddings: "+type(e).__name__;self.mode="bm25+concepts"
        for idx,(id,name,start,end,quote,c) in enumerate(self.chunks):
            length=sum(c.values()); score=0
            for t in terms & c.keys():
                tf=c[t]; score+=log(1+(n-self.df[t]+.5)/(self.df[t]+.5))*tf*2.2/(tf+1.2*(.25+.75*length/self.avg))
            shared={t for t in concept_query & self.concepts[idx] if t.startswith("concept_")}
            score+=0.65*len(shared)
            sem=float(similarities[idx]) if similarities is not None else 0
            if score>0 or sem>=0.78:
                combined=score/(1+score)+0.6*max(0,sem)
                hits.append(Reference(id=id,source=name,start_line=start,end_line=end,quote=quote,score=round(combined,4),method="hybrid" if similarities is not None else self.mode))
        return sorted(hits,key=lambda r:(-r.score,r.id))[:k]
