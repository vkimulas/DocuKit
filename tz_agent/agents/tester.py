"""Test designs, not executed tests. Expected outcomes must not be invented."""
from .base import BaseAgent
from ..models import TestCase, Severity
from ..llm import LLMError

class TestAgent(BaseAgent):
    name = 'tester'

    def run(self, state):
        valid = {r.id: r for r in state.requirements}
        issues = {i.id: i for i in state.issues}
        cases = []
        for r in state.requirements:
            linked = [i for i in state.issues if r.id in (i.location or '').replace(' ', '').split(',')]
            blockers = [i for i in linked if i.severity != Severity.minor]
            cases.append(TestCase(id='', requirement_id=r.id, issue_ids=[i.id for i in linked],
                scenario='Подготовить данные и выполнить действие из требования: ' + r.text,
                expected='Требуется согласовать: ' + '; '.join(i.title for i in blockers) if blockers else 'Сверить результат с исходным требованием; конкретные шаги и ожидаемый результат требуют проверки аналитиком.',
                status='blocked' if blockers else 'review'))
        for i in state.issues:
            if i.severity != Severity.minor and not any(i.id in t.issue_ids for t in cases):
                cases.append(TestCase(id='', issue_ids=[i.id], scenario=i.title, expected='Не определено. ' + (i.suggestion or i.description), status='blocked'))
        if self.llm.enabled and valid and len(state.raw_text)<=18000 and len(state.issues)<=100:
            try:
                data = self.llm.chat_json('Ты QA-инженер. Составь проекты тестов: позитивные, негативные, граничные. Не додумывай ожидаемые результаты. При неопределённости ставь blocked.',
                    'Требования:\n'+self.reqs_block(state)+'\nЗамечания:\n'+self.dumps([i.model_dump(mode='json') for i in state.issues])+ '\nДо 20 наиболее полезных тестов. Формат: [{"requirement_id":"REQ-001","issue_ids":[],"scenario":"предусловия и шаги","expected":"ожидаемый результат","status":"review|blocked"}]')
                if not isinstance(data,list): raise ValueError('list expected')
                extra=[]
                for item in data[:20]:
                    if not isinstance(item,dict) or item.get('requirement_id') not in valid: continue
                    rid=item['requirement_id']; linked=[i.id for i in state.issues if rid in (i.location or '').replace(' ','').split(',')]
                    ids=list(dict.fromkeys(linked+[x for x in item.get('issue_ids',[]) if x in issues]))
                    status='blocked' if item.get('status')=='blocked' or any(issues[x].severity != Severity.minor for x in ids) else 'review'
                    if not isinstance(item.get('scenario'),str) or not isinstance(item.get('expected'),str): continue
                    extra.append(TestCase(id='',requirement_id=rid,issue_ids=ids,scenario=item['scenario'],expected=item['expected'] if status=='review' else 'Ожидаемый результат требует уточнения.',status=status,origin='llm'))
                cases=extra+cases
            except (LLMError, ValueError, TypeError, AttributeError, KeyError) as e:
                state.log(f'[tester] LLM-проход пропущен: {type(e).__name__}')
        elif self.llm.enabled and valid:
            state.log("[tester] LLM-проход пропущен: большой документ; проекты тестов по правилам для всех требований")
        for n,t in enumerate(cases,1): t.id=f'TC-{n:03d}'
        state.tests=cases
        state.log(f'[tester] проектов тест-кейсов: {len(cases)}')
        return state
