"""One-command headless contest entry point. No web server required."""
import argparse, json, sys
from pathlib import Path
from tz_agent.competition import audit, markdown, html_report
from tz_agent.console_cat import LoadingCat, tint

def main(argv=None):
    p=argparse.ArgumentParser(description='DocuKit: проверка требований и отчёт на русском')
    p.add_argument('document',help='PDF с текстовым слоем (также DOCX, MD, TXT)')
    p.add_argument('report',nargs='?',help='Путь к Markdown отчёту')
    p.add_argument('--out','-o',help='Альтернативный способ указать отчёт')
    p.add_argument('--json',dest='json_path',help='Полный машиночитаемый результат')
    p.add_argument('--html',dest='html_path',help='Автономный HTML для ревью')
    p.add_argument('--context',help='Дополнительный документ контекста / глоссарий')
    p.add_argument('--offline',action='store_true',help='Только правила; не считать полноценным LLM-анализом')
    p.add_argument('--require-llm',action='store_true',help='Ошибка вместо отчёта, если ни одна модель не ответила')
    p.add_argument('--allow-partial',action='store_true',help='Устарело: частичный отчёт пишется по умолчанию (код возврата 2)')
    p.add_argument('--strict',action='store_true',help='Не писать отчёт, если LLM проверила не все пункты')
    p.add_argument('--local-only',action='store_true',help='Не отправлять данные в облако')
    p.add_argument('--resume',action='store_true',help='Сохранять проверенные ответы модели и продолжить прерванный прогон (data/llm_cache)')
    a=p.parse_args(argv)
    if a.resume:
        import os
        os.environ['LLM_CACHE']='1'
    try:
        if a.report and a.out:p.error('Укажите report или --out, не оба')
        target=Path(a.report or a.out or 'report.md')
        outputs=[target]+[Path(x) for x in (a.json_path,a.html_path) if x]
        if not Path(a.document).is_file():raise ValueError(f'Файл не найден: {a.document}. Укажите путь к документу требований (например, полный путь или путь относительно текущей папки).')
        from tz_agent.parsing import check_input
        check_input(a.document)
        if a.context:check_input(a.context)
        protected={Path(a.document).resolve()}; protected.update([Path(a.context).resolve()] if a.context else [])
        if len(set(x.resolve() for x in outputs))!=len(outputs) or any(x.resolve() in protected for x in outputs):raise ValueError('Входные и выходные файлы должны быть разными.')
        if a.offline:
            from tz_agent.llm import LLM
            from tz_agent.orchestrator import TZOrchestrator
            from tz_agent.retrieval import KnowledgeDoc
            from tz_agent.parsing import read_file
            llm=LLM(routes=[])
            try:
                with LoadingCat('проверяю правилами'):
                    d=audit(a.document,context=a.context,orch=TZOrchestrator(llm,knowledge=[KnowledgeDoc(name=Path(a.context).name,text=read_file(a.context))] if a.context else []))
            finally:llm.close()
        else:
            with LoadingCat('проверяю документ'):
                d=audit(a.document,local_only=a.local_only,context=a.context)
        if a.require_llm and a.offline:raise ValueError('Нельзя одновременно требовать LLM и отключать её.')
        if not a.offline and d['summary']['partial']:
            print('Покрытие: '+str(d['coverage']),file=sys.stderr)
            for e in d['passport']['llm_events'][-20:]:print(f"{e['model']}: {e['status']}",file=sys.stderr)
        if not a.offline and not d['passport']['models']:
            import os
            hint=''
            if (os.getenv('GEMINI_API_KEY') or os.getenv('LLM_API_KEY')) and os.getenv('LLM_ALLOW_CLOUD','0')!='1':hint=' Ключ задан, но отправка в облако не разрешена: укажите LLM_ALLOW_CLOUD=1 в .env.'
            elif os.getenv('GEMINI_API_KEY') and not os.getenv('GEMINI_MODEL'):hint=' Укажите GEMINI_MODEL (ID модели из Google AI Studio).'
            raise ValueError('LLM не ответила. Проверьте .env, доступ и модель.'+hint+' Для диагностики правил используйте --offline.')
        if not a.offline and d['summary']['partial'] and (a.require_llm or a.strict):raise ValueError('Неполный LLM-анализ (--strict). Проверьте журнал и лимиты модели.')
        for path,content in [(target,markdown(d))]+([(Path(a.json_path),json.dumps(d,ensure_ascii=False,indent=2))] if a.json_path else [])+([(Path(a.html_path),html_report(d))] if a.html_path else []):
            path.parent.mkdir(parents=True,exist_ok=True); path.write_text(content,encoding='utf-8')
        print(tint(f"Отчёт: {target} | Требований: {d['summary']['requirements']} | Решение: {d['decision']['code']} | Режим: {d['passport']['mode']}"))
        if d['summary']['partial'] and not a.offline:
            c=d['coverage'];print(tint(f"Внимание: частичный прогон (LLM проверила {c['individual_checked']}/{c['individual_total']}, набор целиком: {'да' if c['global_checked'] else 'нет'}). Отчёт записан с пометкой; повторите запуск с --resume, когда квота восстановится.",'warn',sys.stderr),file=sys.stderr)
            return 2
        if a.offline:print(tint('Внимание: прогон без LLM (только правила) — диагностический отчёт.','warn'))
        return 0
    except (OSError,ValueError,RuntimeError) as e:
        print(tint('Ошибка: '+str(e),'error',sys.stderr),file=sys.stderr);return 1
if __name__=='__main__':sys.exit(main())
