"""Веб-демо: streamlit run app.py"""
import json
from pathlib import Path
import difflib

import streamlit as st

from tz_agent import TZOrchestrator
from tz_agent.agents.reporter import verdict
from tz_agent.config import settings
from tz_agent.models import Severity
from tz_agent.parsing import read_bytes

st.set_page_config(page_title="DocuKit · проверка ТЗ", page_icon=str(Path(__file__).resolve().parent / "web" / "favicon.png"), layout="wide")
st.title("DocuKit — AI-агент проверки качества ТЗ")
st.caption("Мультиагентная система: структура · качество требований · финтех-экспертиза · непротиворечивость · "
           "уточняющие вопросы · доработка ТЗ")

with st.sidebar:
    st.subheader("Режим")
    st.write(f"LLM: **{'включён — ' + settings.model if settings.llm_enabled else 'офлайн (правила)'}**")
    st.caption("Ключ задаётся в .env: LLM_API_KEY, LLM_BASE_URL, LLM_MODEL")
    st.warning("При включённом облачном LLM текст отправляется выбранному провайдеру. Используйте только разрешённые или обезличенные данные.")
    use_sample = st.button("Загрузить пример ТЗ")

if "orch" not in st.session_state:
    st.session_state.orch = TZOrchestrator()
orch: TZOrchestrator = st.session_state.orch

up = st.file_uploader("Загрузите ТЗ (.docx, .pdf, .md, .txt)", type=["docx", "pdf", "md", "txt"])
text = ""
if up is not None:
    try:
        text = read_bytes(up.getvalue(), up.name)
    except Exception as e:
        st.error(f"Не удалось прочитать файл: {type(e).__name__}")
elif use_sample or st.session_state.get("sample"):
    st.session_state.sample = True
    text = (Path(__file__).parent / "samples/sample_tz_fintech.md").read_text(encoding="utf-8")
text = st.text_area("…или вставьте текст ТЗ", value=text, height=200)

if st.button("🔍 Проанализировать", type="primary", disabled=not text.strip()):
    with st.spinner("Агенты анализируют ТЗ…"):
        try:
            st.session_state.state = orch.analyze(text)
            st.session_state.pop("draft", None)
            st.session_state.pop("after", None)
            st.session_state["round"] = st.session_state.get("round",0)+1
        except ValueError as e:
            st.error(str(e))

state = st.session_state.get("state")
if state:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Оценка ТЗ", f"{state.overall_score}/100")
    c2.metric("Требований", len(state.requirements))
    c3.metric("Критичных замечаний", sum(i.severity == Severity.critical for i in state.issues))
    c4.metric("Вопросов заказчику", len(state.questions))
    st.info(verdict(state.overall_score))
    st.caption(f"{state.mode} · Оценка эвристическая, не сертификация. Справочные ссылки требуют проверки применимости.")
    st.bar_chart({s.name: s.score for s in state.scores}, horizontal=True)

    tab_q, tab_i, tab_test, tab_r, tab_t = st.tabs(["❓ Уточняющие вопросы", "⚠️ Замечания", "Тест-кейсы", "📄 Отчёт", "🧠 Журнал агентов"])
    with tab_q:
        st.write("Ответьте на вопросы. Подтвердите или вручную исправьте проект ТЗ перед повторным анализом.")
        st.caption("Офлайн: для автоматической подстановки в отдельный пункт введите полное требование «Система должна…». Противоречия правятся в обоих исходных пунктах.")
        rev=st.session_state.get("round",0)
        with st.form(f"answers_{rev}"):
            answers = {}
            for q in state.questions:
                st.markdown(f"**{q.id}** · приоритет {q.priority} — {q.text}")
                st.caption(f"Зачем: {q.why} · {', '.join(q.issue_ids)}")
                choice = st.selectbox("Вариант", ["—"] + q.options, key=f"o_{rev}_{q.id}") if q.options else "—"
                free = st.text_input("Ответ", key=f"a_{rev}_{q.id}")
                ans = free or (choice if choice != "—" else "")
                if ans: answers[q.id] = ans
            if st.form_submit_button("Подготовить проект правок"):
                with st.spinner("Подготовка…"):
                    proposed, draft=orch.propose_answers(state,answers)
                    st.session_state.draft=(proposed,draft)
                    st.session_state["draft_rev"]=st.session_state.get("draft_rev",0)+1
        if "draft" in st.session_state:
            proposed,draft=st.session_state.draft
            with st.expander("Ответы и предлагаемые изменения",expanded=True):
                for decision in proposed.decisions: st.write(decision)
                diff="\n".join(difflib.unified_diff(state.raw_text.splitlines(),draft.splitlines(),fromfile="до",tofile="проект",lineterm=""))
                st.code(diff or "Автоматических изменений нет: исправьте текст вручную.",language="diff")
            edited=st.text_area("Проверенный текст новой версии",value=draft,height=350,key=f"edit_{st.session_state['draft_rev']}")
            if st.button("Подтвердить текст и повторить анализ",type="primary"):
                try:
                    with st.spinner("Повторный анализ…"):
                        after=orch.analyze(edited)
                    after.decisions=state.decisions+proposed.decisions
                    st.session_state.after=(state.overall_score,after,edited)
                except ValueError as e: st.error(str(e))
        if "after" in st.session_state:
            b, after, improved = st.session_state.after
            st.metric("Повторная оценка", f"{after.overall_score}/100", f"{after.overall_score-b:+.1f}")
            st.download_button("Улучшенное ТЗ (.md)", improved, "improved_tz.md")
            st.download_button("Новый отчёт (.md)", orch.report(after,b), "tz_report_after.md")
            if st.button("Продолжить уточнения новой версии"):
                st.session_state.state=after
                st.session_state.pop("draft",None)
                st.session_state.pop("after",None)
                st.session_state.round=rev+1
                st.rerun()
    with tab_i:
        sev = st.multiselect("Серьёзность", [s.value for s in Severity], default=[s.value for s in Severity])
        for i in state.issues:
            if i.severity.value in sev:
                icon = {"critical": "🔴", "major": "🟠", "minor": "🟡"}[i.severity.value]
                with st.expander(f"{icon} {i.id} · {i.title}" + (f" · {i.location}" if i.location else "")):
                    st.write(i.description)
                    for quote in i.evidence_quotes:
                        st.text(quote)
                    st.caption(f"Доказательство: {i.evidence_status}")
                    if i.suggestion:
                        st.markdown(f"✅ **Рекомендация:** {i.suggestion}")
                    if i.standard_ref:
                        st.caption(f"📘 {i.standard_ref} · агент: {i.agent}")
    with tab_test:
        st.caption("Проекты тест-кейсов, не результаты исполнения. blocked — требуется уточнение; review — требуется проверка QA.")
        st.dataframe([t.model_dump(mode="json") for t in state.tests],use_container_width=True)
    with tab_r:
        report = orch.report(state)
        st.download_button("⬇️ Отчёт (.md)", report, "tz_report.md")
        st.download_button("⬇️ Результат (.json)", json.dumps(state.model_dump(mode="json"), ensure_ascii=False, indent=2),
                           "tz_result.json")
        st.markdown(report)
    with tab_t:
        for t in state.trace:
            st.text(t)
