import os

os.environ["FORCE_OFFLINE"] = "1"

from tz_agent import TZOrchestrator  # noqa: E402
from tz_agent.llm import parse_json  # noqa: E402
from tz_agent.parsing import extract_requirements, read_file, split_sections  # noqa: E402

SAMPLE = os.path.join(os.path.dirname(__file__), "..", "samples", "sample_tz_fintech.md")


def _state():
    return TZOrchestrator().analyze(read_file(SAMPLE))


def test_parsing():
    secs = split_sections(read_file(SAMPLE))
    assert len(secs) >= 6
    reqs = extract_requirements(secs)
    assert len(reqs) >= 12


def test_finds_seeded_defects():
    st = _state()
    cats = {i.category for i in st.issues}
    assert "ambiguity" in cats            # «быстро», «интуитивно»
    assert "incomplete" in cats           # «и т.д.», «уточнить»
    assert "duplicate" in cats            # история операций x2
    assert "domain:auth" in cats          # нет аутентификации
    assert "domain:aml" in cats           # нет KYC/AML
    assert any(c.startswith("missing_section:acceptance") for c in cats)
    assert not any(i.category == "contradiction" for i in st.issues)  # совместимые верхние границы и разные уровни


def test_no_false_positive_ui_in_latin_word():
    st = _state()
    assert not any("QuickPay" in (i.location or "") for i in st.issues)


def test_questions_prioritized_and_limited():
    st = _state()
    assert 0 < len(st.questions) <= 10
    assert st.questions[0].priority == 1
    assert all(q.why for q in st.questions)
    assert any(q.text.startswith("REQ-") for q in st.questions)  # есть вопросы по конкретным пунктам


def test_arbitrary_answers_do_not_improve_score():
    orch = TZOrchestrator()
    st = orch.analyze(read_file(SAMPLE))
    answers = {q.id: "Значение согласовано: 99,9%, p95 ≤ 1 с, TLS 1.3, KYC через eGov" for q in st.questions}
    before, after, improved = orch.apply_answers(st, answers)
    assert after.overall_score == before.overall_score
    assert improved == st.raw_text
    assert before.decisions and not st.decisions


def test_parse_json_robust():
    assert parse_json('Вот ответ:\n```json\n[{"a": 1}]\n```') == [{"a": 1}]
    assert parse_json('текст {"x": 2} текст') == {"x": 2}


def test_docx_roundtrip(tmp_path):
    import docx

    d = docx.Document()
    d.add_heading("Требования к безопасности", 1)
    d.add_paragraph("Система должна быстро работать и т.д.")
    p = tmp_path / "t.docx"
    d.save(p)
    text = read_file(p)
    assert "# Требования к безопасности" in text
    st = TZOrchestrator().analyze(text)
    assert any(i.category == "ambiguity" for i in st.issues)


class FakeLLM:
    """Имитация LLM: проверяет, что LLM-ветки всех агентов корректно разбирают ответы."""
    enabled = True
    calls = 0

    def chat(self, system, user, temperature=None):
        return "Система должна выполнять перевод за ≤ 2 с (p95) при нагрузке 200 TPS."

    def chat_json(self, system, user):
        if "Черновые вопросы" in user:
            return [{"text": "Какой SLA нужен?", "why": "архитектура", "issue_ids": ["ISS-001"], "priority": 1,
                     "options": ["99,9%"]}]
        if "Оглавление" in user:
            return [{"title": "Требования смешаны с решениями", "description": "…", "severity": "minor"}]
        if "противореч" in system.lower():
            return [{"req_ids": "REQ-001, REQ-002", "title": "Конфликт", "description": "…", "severity": "major"}]
        if "доменных рисков" in user:
            return [{"title": "Нет лимитов P2P", "description": "…", "severity": "critical",
                     "question": "Какие лимиты переводов?", "standard_ref": "АРРФР"}]
        return [{"req_id": "REQ-002", "category": "infeasible", "severity": "major", "title": "Нереализуемо",
                 "description": "…", "suggestion": "…"}]


def test_llm_branches_with_fake_llm():
    orch = TZOrchestrator(llm=FakeLLM())
    st = orch.analyze(read_file(SAMPLE))
    agents = {i.agent for i in st.issues}
    assert {"structure+llm", "quality+llm", "domain+llm", "consistency+llm"} <= agents
    assert st.questions[0].text == "Какой SLA нужен?"
    before, after, improved = orch.apply_answers(st, {"Q1": "99,9%"})
    assert before.answers_applied
